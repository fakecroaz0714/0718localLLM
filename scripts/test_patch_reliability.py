"""Verification script testing the reliability, idempotency, and recovery of patch_openmp.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    """Test symlink repair only in a temporary runtime, never the active venv."""
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = tmp_path / "lib" / py_ver / "site-packages"
    for relative in ["torch/lib", "faiss/.dylibs"]:
        (packages / relative).mkdir(parents=True)
    (packages / "torch/lib/libomp.dylib").write_bytes(b"test runtime")
    (packages / "faiss/.dylibs/libomp.dylib").write_bytes(b"duplicate runtime")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))


# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.patch_openmp import is_in_virtualenv, unify_openmp_runtimes  # noqa: E402


def test_virtualenv_detection() -> None:
    print("\n--- Test 1: Virtualenv Guard ---")
    in_venv = is_in_virtualenv()
    print(f"is_in_virtualenv() = {in_venv}, sys.prefix = {sys.prefix}")
    assert in_venv, "Expected to be running inside a virtual environment (.venv)."
    print("--> Virtualenv detection passed.")


def test_idempotent_execution() -> None:
    print("\n--- Test 2: Idempotent Execution ---")
    # First execution ensures it is unified
    run1 = unify_openmp_runtimes(require_venv=True)
    assert run1 is True, "Run 1 failed to unify."

    # Second execution should recognize already unified without modifying
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    faiss_omp = Path(sys.prefix) / "lib" / py_ver / "site-packages" / "faiss" / ".dylibs" / "libomp.dylib"
    mtime_before = faiss_omp.lstat().st_mtime

    run2 = unify_openmp_runtimes(require_venv=True)
    assert run2 is True, "Run 2 failed."

    mtime_after = faiss_omp.lstat().st_mtime
    assert mtime_before == mtime_after, "File was unnecessarily modified on second idempotent run."
    print("--> Idempotency passed: no unnecessary modifications on repeated run.")


def test_broken_symlink_recovery() -> None:
    print("\n--- Test 3: Broken Symlink Detection & Recovery ---")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    faiss_omp = Path(sys.prefix) / "lib" / py_ver / "site-packages" / "faiss" / ".dylibs" / "libomp.dylib"
    torch_omp = Path(sys.prefix) / "lib" / py_ver / "site-packages" / "torch" / "lib" / "libomp.dylib"

    # Intentionally point faiss_omp to a non-existent path
    dummy_target = Path("/tmp/non_existent_openmp_runtime.dylib")
    if faiss_omp.is_symlink() or faiss_omp.exists():
        faiss_omp.unlink()
    faiss_omp.symlink_to(dummy_target)
    assert faiss_omp.is_symlink()
    assert not faiss_omp.exists(), "Dummy symlink should be broken."

    print(f"Created intentional broken symlink pointing to: {dummy_target}")

    # Run unify_openmp_runtimes - should detect broken symlink, unlink, and restore torch_omp
    recovered = unify_openmp_runtimes(require_venv=True)
    assert recovered is True, "Recovery failed."
    assert faiss_omp.is_symlink()
    assert faiss_omp.resolve(strict=True) == torch_omp.resolve(strict=True)
    print("--> Broken symlink successfully detected and repaired.")


def test_missing_library_safety() -> None:
    print("\n--- Test 4: Missing Library Safety Check ---")
    # Test execution outside virtual environment guard
    import unittest.mock

    with unittest.mock.patch("scripts.patch_openmp.is_in_virtualenv", return_value=False):
        result = unify_openmp_runtimes(require_venv=True)
        assert result is False, "Utility should block execution when outside virtualenv."
    print("--> Non-venv execution safely rejected.")


def main() -> None:
    print("======================================================================")
    print("Testing OpenMP Patch Utility Reliability and Recovery")
    print("======================================================================")
    test_virtualenv_detection()
    test_idempotent_execution()
    test_broken_symlink_recovery()
    test_missing_library_safety()
    print("\n======================================================================")
    print("ALL RELIABILITY AND RECOVERY TESTS PASSED SUCCESSFULLY!")
    print("======================================================================")


if __name__ == "__main__":
    main()
