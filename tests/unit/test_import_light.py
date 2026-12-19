"""Subprocess import-hygiene tests ensuring zero heavy imports at module load time."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")


def _run_py(code: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_package_root_is_stdlib_only() -> None:
    res = _run_py(
        "import sys, bytelatch; "
        "heavy = {'torch', 'triton', 'numpy', 'transformers', 'xgrammar', 'vllm', 'sglang'}; "
        "loaded = heavy.intersection(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
