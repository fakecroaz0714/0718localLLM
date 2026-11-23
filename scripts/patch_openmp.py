"""Environment maintenance script to unify OpenMP runtimes on macOS Apple Silicon.

PyTorch and FAISS on macOS bundle their own precompiled copies of libomp.dylib.
When dyld loads two distinct libomp binaries, OpenMP detects a duplicate runtime and aborts.
This utility replaces faiss/.dylibs/libomp.dylib with a symbolic link to torch/lib/libomp.dylib,
allowing dyld to load a single canonical OpenMP runtime instance across all modules without
needing the unsafe KMP_DUPLICATE_LIB_OK environment variable.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def is_in_virtualenv() -> bool:
    """Check if Python is running inside a virtual environment."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def unify_openmp_runtimes(require_venv: bool = True) -> bool:
    """Detect and unify duplicate OpenMP runtimes between PyTorch and FAISS.

    Args:
        require_venv: If True, prevents execution outside a virtual environment (default: True).

    Returns:
        True if the OpenMP runtime is successfully unified, False otherwise.
    """
    if sys.platform != "darwin":
        logger.info("Non-macOS platform detected; OpenMP unification is not required.")
        return True

    if require_venv and not is_in_virtualenv():
        logger.error(
            "Execution blocked: Refusing to modify packages outside a virtual environment. "
            f"Active sys.prefix is: {sys.prefix}"
        )
        return False

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = Path(sys.prefix) / "lib" / py_ver / "site-packages"

    faiss_dir = site_packages / "faiss"
    faiss_dylibs = faiss_dir / ".dylibs"
    faiss_omp = faiss_dylibs / "libomp.dylib"

    torch_dir = site_packages / "torch"
    torch_omp = torch_dir / "lib" / "libomp.dylib"

    # 1. Verify PyTorch installation and OpenMP library existence
    if not torch_dir.exists():
        logger.warning(f"PyTorch package not found at: {torch_dir}")
        return False

    if not torch_omp.exists():
        logger.warning(f"PyTorch OpenMP library not found at: {torch_omp}")
        return False

    # 2. Verify FAISS package installation
    if not faiss_dir.exists():
        logger.warning(f"FAISS package not found at: {faiss_dir}")
        return False

    faiss_dylibs.mkdir(parents=True, exist_ok=True)

    # 3. Check for existing valid unification (idempotency check)
    if faiss_omp.is_symlink():
        try:
            target = faiss_omp.resolve(strict=True)
            if target == torch_omp.resolve(strict=True):
                logger.info("OpenMP runtime is already unified: faiss libomp points to torch libomp.")
                return True
        except FileNotFoundError:
            logger.info("Detected broken symlink at faiss libomp; will recreate link to torch libomp.")

    # 4. Safely replace with unified symlink
    logger.info("Unifying OpenMP runtimes: linking faiss libomp to torch libomp...")
    try:
        if faiss_omp.is_symlink() or faiss_omp.exists():
            faiss_omp.unlink()
        faiss_omp.symlink_to(torch_omp.resolve())
        logger.info(f"Successfully unified OpenMP runtime: {faiss_omp} -> {torch_omp.resolve()}")
        return True
    except Exception as exc:
        logger.error(f"Failed to unify OpenMP runtime: {exc}")
        return False


if __name__ == "__main__":
    success = unify_openmp_runtimes()
    sys.exit(0 if success else 1)
