"""Java-to-Python adapters for HumanEval-X, TransCoder, and CodeNet."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from semtrans.utils.benchmarks import load_codenet
from semtrans.utils.cpp_benchmarks import _load_jsonl_by_task_id


def load_humaneval_x_java_to_python(
    java_path: str,
    python_path: str,
    limit: Optional[int] = None,
) -> List[Dict]:
    """Join Java sources to the official Python declarations and tests by task ID."""
    java_records = _load_jsonl_by_task_id(java_path)
    python_records = _load_jsonl_by_task_id(python_path)
    missing_python = sorted(set(java_records) - set(python_records))
    if missing_python:
        raise ValueError(
            f"Python HumanEval-X split is missing {len(missing_python)} Java task IDs "
            f"(first: {missing_python[0]})"
        )
    tasks = []
    for split_key, record in java_records.items():
        task_id = str(record.get("task_id") or record.get("id") or "")
        python = python_records[split_key]
        source = str(record.get("prompt", "")) + str(record.get("canonical_solution", ""))
        reference = str(python.get("prompt", "")) + str(python.get("canonical_solution", ""))
        declaration = str(python.get("declaration", ""))
        python_test = str(python.get("test", ""))
        if not source.strip() or not reference.strip() or not declaration.strip() or not python_test.strip():
            raise ValueError(f"incomplete HumanEval-X Java-to-Python task {task_id}")
        tasks.append({
            "id": task_id,
            "source_code": source,
            "source_language": "Java",
            "reference_code": reference,
            "reference_language": "Python",
            "target_language": "python",
            "python_test": python_test + '\nprint("ALL_TESTS_PASSED")\n',
            "target_interface": declaration,
            "interface_mode": "free_function",
            "test_count": len(re.findall(r"\bassert\b", python_test)),
            "test_count_kind": "official_python_assertions",
        })
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def _transcoder_test_count(harness: str) -> int:
    tree = ast.parse(harness)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "param" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, (list, tuple)):
                return len(value)
    return 0


def _transcoder_interface(harness: str) -> str:
    tree = ast.parse(harness)
    target = next(
        (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "f_gold"),
        None,
    )
    if target is None:
        raise ValueError("missing f_gold in TransCoder Python harness")
    return f"def f_filled({ast.unparse(target.args)}):"


def load_transcoder_java_to_python(root: str, limit: Optional[int] = None) -> List[Dict]:
    """Load every shipped Python differential driver with its Java source method."""
    root_path = Path(root)
    rows: Dict[str, Dict] = {}
    with (root_path / "testable_samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["id"])
            if task_id in rows:
                raise ValueError(f"duplicate TransCoder task ID {task_id}")
            rows[task_id] = row

    harnesses = sorted((root_path / "transcoder_evaluation_gfg" / "python").glob("*.py"))
    if not harnesses:
        raise FileNotFoundError(f"no TransCoder Python harnesses under {root_path}")
    tasks = []
    for path in harnesses:
        if path.stem not in rows:
            raise ValueError(f"no Java source for TransCoder Python harness {path.stem}")
        harness = path.read_text(encoding="utf-8")
        if harness.count("#TOFILL") != 1:
            raise ValueError(f"unsupported TransCoder Python harness structure: {path}")
        test_count = _transcoder_test_count(harness)
        if test_count <= 0:
            raise ValueError(f"empty TransCoder Python tests for {path.stem}")
        interface = _transcoder_interface(harness)
        reference_prefix = harness[:harness.index("#TOFILL")]
        reference = re.sub(r"\bf_gold\b", "f_filled", reference_prefix)
        python_test = harness.replace("#TOFILL", "") + (
            "\nif __name__ == '__main__':\n"
            "    if not param or n_success != len(param):\n"
            "        raise AssertionError(f'TransCoder tests failed: {n_success}/{len(param)}')\n"
            "    print('ALL_TESTS_PASSED')\n"
        )
        source = str(rows[path.stem].get("java", ""))
        if not source.strip():
            raise ValueError(f"empty Java source for TransCoder task {path.stem}")
        tasks.append({
            "id": f"TransCoder/{path.stem}",
            "source_code": source,
            "source_language": "Java",
            "reference_code": reference,
            "reference_language": "Python",
            "target_language": "python",
            "python_test": python_test,
            "target_interface": interface + " Define this as a module-level function.",
            "interface_mode": "free_function",
            "test_count": test_count,
            "test_count_kind": "shipped_differential_cases",
        })
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_codenet_java_to_python(root: str, limit: Optional[int] = None) -> List[Dict]:
    """Use each Java submission's own stdin/stdout pair for a complete Python program."""
    tasks = load_codenet(root, limit=limit, language="Java")
    for task in tasks:
        task["source_language"] = "Java"
        task["target_language"] = "python"
        task["target_interface"] = (
            "A complete Python 3 program; read stdin and write stdout. Include the entry point."
        )
    return tasks
