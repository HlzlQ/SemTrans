"""Python-to-C++ adapters for HumanEval-X, TransCoder, and CodeNet."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from semtrans.utils.benchmarks import load_codenet
from semtrans.utils.cpp_runner import extract_cpp_code


def _load_jsonl_by_task_id(data_path: str) -> Dict[str, Dict]:
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"HumanEval-X split not found: {data_path}")
    records: Dict[str, Dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = str(record.get("task_id") or record.get("id") or "")
            if not task_id:
                raise ValueError(f"missing task_id at {data_path}:{line_number}")
            split_key = task_id.rsplit("/", 1)[-1]
            if split_key in records:
                raise ValueError(f"duplicate task_id {task_id!r} in {data_path}")
            records[split_key] = record
    return records


def load_humaneval_x_python_to_cpp(
    cpp_path: str,
    python_path: str,
    limit: Optional[int] = None,
    task_ids: Optional[Sequence[str]] = None,
) -> List[Dict]:
    """Join Python sources to C++ declarations and tests by numeric task ID."""
    cpp_records = _load_jsonl_by_task_id(cpp_path)
    python_records = _load_jsonl_by_task_id(python_path)
    missing_python = sorted(set(cpp_records) - set(python_records))
    if missing_python:
        raise ValueError(
            f"Python HumanEval-X split is missing {len(missing_python)} C++ task IDs "
            f"(first: {missing_python[0]})"
        )
    wanted = {task_id.rsplit("/", 1)[-1] for task_id in task_ids} if task_ids else None
    tasks = []
    for split_key, record in cpp_records.items():
        if wanted is not None and split_key not in wanted:
            continue
        task_id = str(record.get("task_id") or record.get("id") or "")
        python = python_records[split_key]
        source = str(python.get("prompt", "")) + str(python.get("canonical_solution", ""))
        declaration = str(record.get("declaration", ""))
        # The upstream CPP/38 declaration truncates decode_cyclic's canonical body.
        if task_id == "CPP/38":
            declaration = str(record.get("prompt", ""))
        cpp_test = str(record.get("test", ""))
        if not source.strip() or not declaration.strip() or not cpp_test.strip():
            raise ValueError(f"incomplete HumanEval-X C++ task {task_id}")
        declarations = list(re.finditer(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", declaration))
        if not declarations:
            raise ValueError(f"missing C++ target declaration for HumanEval-X task {task_id}")
        target_match = declarations[-1]
        function_start = declaration.rfind("\n", 0, target_match.start()) + 1
        cpp_prefix = declaration[:function_start]
        function_declaration = declaration[function_start:]
        tasks.append({
            "id": task_id,
            "source_code": source,
            "reference_code": function_declaration + "\n" + str(record.get("canonical_solution", "")),
            "reference_language": "C++",
            "cpp_prefix": cpp_prefix,
            "cpp_declaration": function_declaration,
            "cpp_test": cpp_test,
            "target_interface": declaration,
            "interface_mode": "free_function",
            "test_count": len(re.findall(r"\bassert\s*\(", cpp_test)),
            "test_count_kind": "static_assertion_or_call_count",
        })
        if limit is not None and len(tasks) >= limit:
            break
    if wanted is not None:
        found = {task["id"].rsplit("/", 1)[-1] for task in tasks}
        if wanted - found:
            raise ValueError("one or more requested HumanEval-X task IDs were not found")
    return tasks


_CPP_RESULT_LINE = 'cout << "#Results:" << " " << n_success << ", " << param0.size();'


def _initializer_test_count(harness: str) -> int:
    match = re.search(r"\bparam0\s*(?:=\s*)?\{", harness)
    if not match:
        return len(re.findall(r"\bparam0\.push_back\s*\(", harness))
    start = match.end() - 1
    depth = 0
    end = None
    for index in range(start, len(harness)):
        if harness[index] == "{":
            depth += 1
        elif harness[index] == "}":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        return 0
    body = harness[start + 1:end].strip()
    if not body:
        return 0
    depth = 0
    count = 1
    quote = ""
    escaped = False
    for char in body:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in ('"', "'"):
            quote = char
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            count += 1
    return count


def load_transcoder_cpp(root: str, limit: Optional[int] = None) -> List[Dict]:
    """Load TransCoder tasks with a usable shipped C++ differential driver."""
    root_path = Path(root)
    rows: Dict[str, Dict] = {}
    samples_path = root_path / "testable_samples.jsonl"
    if not samples_path.is_file():
        raise FileNotFoundError(f"TransCoder sample index not found: {samples_path}")
    with samples_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["id"])
            if task_id in rows:
                raise ValueError(f"duplicate TransCoder task ID {task_id}")
            rows[task_id] = row

    harnesses = sorted((root_path / "transcoder_evaluation_gfg" / "cpp").glob("*.cpp"))
    if not harnesses:
        raise FileNotFoundError(f"no TransCoder C++ harnesses under {root_path}")
    tasks = []
    for path in harnesses:
        harness = path.read_text(encoding="utf-8")
        if "//TOFILL" not in harness:
            continue
        if path.stem not in rows:
            raise ValueError(f"no Python source for TransCoder C++ harness {path.stem}")
        if harness.count("//TOFILL") != 1 or _CPP_RESULT_LINE not in harness:
            raise ValueError(f"unsupported TransCoder C++ harness structure: {path}")
        gold = re.search(r"\bf_gold\s*\(", harness)
        if not gold:
            raise ValueError(f"missing f_gold in TransCoder C++ harness: {path}")
        function_start = harness.rfind("\n", 0, gold.start()) + 1
        tofill = harness.index("//TOFILL")
        if function_start >= tofill:
            raise ValueError(f"invalid reference layout in TransCoder C++ harness: {path}")
        opening_brace = harness.find("{", gold.end())
        if opening_brace == -1 or opening_brace > tofill:
            raise ValueError(f"invalid f_gold signature in TransCoder C++ harness: {path}")

        prefix = harness[:function_start]
        reference = harness[function_start:tofill]
        reference = re.sub(r"\bf_gold\b", "f_filled", reference)
        signature = harness[function_start:opening_brace].strip()
        signature = re.sub(r"\bf_gold\b", "f_filled", signature, count=1) + ";"
        cpp_test = harness[function_start:].replace("//TOFILL", "")
        cpp_test = cpp_test.replace(
            _CPP_RESULT_LINE,
            'if (param0.size() == 0 || n_success != param0.size()) {\n'
            '        std::cerr << "TransCoder tests failed: " << n_success << "/" << param0.size();\n'
            '        return 1;\n'
            '    }\n    ' + _CPP_RESULT_LINE,
        )
        test_count = _initializer_test_count(harness)
        if test_count <= 0:
            raise ValueError(f"empty TransCoder C++ tests for {path.stem}")
        tasks.append({
            "id": f"TransCoder/{path.stem}",
            "source_code": str(rows[path.stem]["python"]),
            "reference_code": reference,
            "reference_language": "C++",
            "cpp_prefix": prefix,
            "cpp_test": cpp_test,
            "target_interface": signature + " Define this as a free function, not a class member.",
            "interface_mode": "free_function",
            "test_count": test_count,
            "test_count_kind": "shipped_differential_cases",
        })
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_codenet_cpp(root: str, limit: Optional[int] = None) -> List[Dict]:
    """Reuse each Python submission's own tests for a complete C++ program."""
    tasks = load_codenet(root, limit=limit, language="Python")
    for task in tasks:
        task["target_interface"] = (
            "A complete C++17 program with int main(); read stdin and write stdout."
        )
        task["target_language"] = "cpp"
    return tasks
