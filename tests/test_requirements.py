"""
Guard that ``requirements.txt`` covers every third-party import.

The original bug this prevents: ``scripts/train.py`` imported ``yaml`` while
``requirements.txt`` did not list PyYAML, so a clean install crashed immediately.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from typing import Set

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Import name -> distribution name, where they differ.
IMPORT_TO_DISTRIBUTION = {
    "yaml": "pyyaml",
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "google": "protobuf",
}
SKIP_PACKAGES = {"semtrans", "scripts", "tests", "src"}


def _declared_distributions() -> Set[str]:
    """Return the distribution names listed in requirements.txt."""
    declared: Set[str] = set()
    path = os.path.join(REPO_ROOT, "requirements.txt")
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.split("#")[0].strip()
            if not line or line.startswith("-"):
                continue
            name = re.split(r"[<>=!~\[;]", line)[0].strip().lower()
            if name:
                declared.add(name)
    return declared


def _imported_top_level_modules() -> Set[str]:
    """Collect imports from SemTrans-owned source and test directories."""
    found: Set[str] = set()
    for source_dir in ("semtrans", "scripts", "examples", "tests"):
        source_root = os.path.join(REPO_ROOT, source_dir)
        for root, _, files in os.walk(source_root):
            for filename in files:
                if not filename.endswith(".py"):
                    continue
                path = os.path.join(root, filename)
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        tree = ast.parse(handle.read())
                except (SyntaxError, UnicodeDecodeError):
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            found.add(alias.name.split(".")[0])
                    elif isinstance(node, ast.ImportFrom):
                        if node.level == 0 and node.module:
                            found.add(node.module.split(".")[0])
    return found


def test_requirements_cover_all_third_party_imports():
    declared = _declared_distributions()
    imported = _imported_top_level_modules()

    stdlib = set(sys.stdlib_module_names)
    third_party = {
        module for module in imported if module not in stdlib and module not in SKIP_PACKAGES
    }

    missing = set()
    for module in third_party:
        distribution = IMPORT_TO_DISTRIBUTION.get(module, module)
        if distribution.lower() not in declared:
            missing.add(f"{module} (from {distribution})")

    assert not missing, f"requirements.txt is missing: {sorted(missing)}"
    assert "pyyaml" in declared, "PyYAML is imported as `yaml` by the training scripts"
