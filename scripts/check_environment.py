#!/usr/bin/env python3
"""
Environment doctor: report what the pipeline can and cannot do here.

This prints the concrete facts a reviewer needs to interpret a run -- Python and
Java versions, GPU availability, which dependencies import, and where each
dataset and model was found -- without training anything.

Usage::

    export PYTHONPATH="$PWD"
    python scripts/check_environment.py
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import subprocess
import sys
from typing import List

from semtrans.utils.config import resolve_data_path
from semtrans.utils.cpp_runner import cpp_tool_version
from semtrans.utils.java_runner import java_available

REQUIRED_MODULES = ["torch", "transformers", "yaml", "datasketch", "numpy", "scipy"]
OPTIONAL_MODULES = ["accelerate", "pytest", "sentencepiece"]


def _module_version(name: str) -> str:
    """Return ``name==version`` or the import error message."""
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"MISSING ({type(exc).__name__})"
    return f"{getattr(module, '__version__', 'unknown')}"


def _gpu_report() -> str:
    """Summarise GPU availability."""
    try:
        import torch
    except Exception:
        return "torch unavailable"
    if not torch.cuda.is_available():
        return "no CUDA device (CPU only)"
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return f"{len(names)} device(s): " + ", ".join(sorted(set(names)))


def _java_version() -> str:
    """Return the javac version string."""
    if not java_available():
        return "javac/java NOT FOUND"
    try:
        completed = subprocess.run(
            ["javac", "-version"], capture_output=True, text=True, timeout=20
        )
        return (completed.stdout or completed.stderr).strip()
    except Exception as exc:  # pragma: no cover
        return f"error: {exc}"


def main(argv=None) -> int:
    """Print the environment report."""
    parser = argparse.ArgumentParser(description="Report the SemTrans environment")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    lines: List[str] = []
    lines.append("=" * 70)
    lines.append("SEMTRANS ENVIRONMENT")
    lines.append("=" * 70)
    lines.append(f"python           {sys.version.split()[0]} ({platform.platform()})")
    lines.append(f"javac            {_java_version()}")
    lines.append(f"g++              {cpp_tool_version() or 'NOT FOUND'}")
    lines.append(f"cuda             {_gpu_report()}")
    lines.append("")
    lines.append("required modules:")
    for name in REQUIRED_MODULES:
        lines.append(f"  {name:<16} {_module_version(name)}")
    lines.append("optional modules:")
    for name in OPTIONAL_MODULES:
        lines.append(f"  {name:<16} {_module_version(name)}")

    lines.append("")
    lines.append("data:")
    for kind, default in (
        ("pyx", "data/PyX/pyx.jsonl"),
        ("d2", "data/D2.jsonl"),
        ("humaneval_x", "evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl"),
        ("humaneval_x_cpp", "evaluation_dataset/ZhipuAI/humaneval-x/data/cpp/data/humaneval.jsonl"),
        ("humaneval_x_python", "evaluation_dataset/ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl"),
        ("transcoder", "evaluation_dataset/TransCoder_cleaned"),
        ("codenet", "evaluation_dataset/codenet"),
    ):
        resolved = resolve_data_path(default, kind=kind)
        lines.append(f"  {kind:<16} {resolved or 'NOT FOUND (searched: ' + default + ')'}")

    lines.append("")
    lines.append("models (resolved locally, else the hub id is used):")
    from semtrans.utils.model_utils import resolve_model_reference

    for model in ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct"):
        resolved = resolve_model_reference(model)
        marker = "local" if os.path.isdir(resolved) else "not cached locally"
        lines.append(f"  {model:<42} {marker} -> {resolved}")

    for model in ("microsoft/codebert-base",):
        resolved = resolve_model_reference(model)
        marker = "local" if os.path.isdir(resolved) else "not cached locally"
        lines.append(f"  {model:<42} {marker} -> {resolved}")

    lines.append("=" * 70)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
