"""
HumanEval-X (Python -> Java) evaluation harness.

HumanEval-X ships, for every task, a Java ``declaration`` (imports plus the
``class Solution`` header and method signature), a ``canonical_solution`` and a
``test`` field that is a complete ``Main`` class throwing ``AssertionError`` when
a check fails.  Because the target signature is fixed by the benchmark, the
model has to produce the *body* only, wrapped so that:

* the benchmark's ``Main`` can call ``Solution.<method>``;
* the solution class is named ``Solution`` exactly.

The harness therefore asks the model for a full ``Solution`` class and, when the
generated code lacks the benchmark signature, splices the generated body into
the benchmark declaration as a fallback attempt.  Both attempts are verified by
real ``javac`` + ``java`` execution.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from semtrans.utils.java_runner import (
    COMPILATION_ERROR,
    JavaTestResult,
    run_java_main_test,
)

logger = logging.getLogger(__name__)

_METHOD_DECL = re.compile(
    r"public\s+[\w<>\[\], .]+\s+(\w+)\s*\(([^)]*)\)"
)
_IMPORT_LINE = re.compile(r"^\s*import\s+[^;]+;\s*$", re.MULTILINE)


def _test_with_declaration_imports(declaration: str, java_test: str) -> str:
    """Add task imports to the separate Main compilation unit."""
    imports = _IMPORT_LINE.findall(declaration)
    return "\n".join(imports + [java_test]) if imports else java_test


@dataclass
class HumanEvalXTask:
    """One HumanEval-X Python->Java task."""

    task_id: str
    prompt: str
    declaration: str
    canonical_solution: str
    java_test: str
    text: str = ""
    python_source: str = ""

    @property
    def method_name(self) -> str:
        """Name of the method declared by the benchmark."""
        names = _METHOD_DECL.findall(self.declaration)
        return names[-1][0] if names else ""

    @property
    def java_signature(self) -> str:
        """The benchmark's method signature (``public T m(args)``)."""
        names = _METHOD_DECL.findall(self.declaration)
        if not names:
            return ""
        return names[-1][0] + "(" + names[-1][1] + ")"

    def reference_solution(self) -> str:
        """
        Return a compilable reference Java program.

        Returns:
            ``declaration`` + ``canonical_solution``, i.e. a complete class.
        """
        return f"{self.declaration}\n{self.canonical_solution}"


def load_humaneval_x_java(
    data_path: str,
    limit: Optional[int] = None,
    task_ids: Optional[Sequence[str]] = None,
) -> List[HumanEvalXTask]:
    """
    Load the HumanEval-X Java split from a local JSONL file.

    Args:
        data_path: Path to ``data/java/data/humaneval.jsonl``.
        limit: Optional cap on the number of tasks.
        task_ids: Optional whitelist of task ids (e.g. ``["Java/0"]``).

    Returns:
        List of :class:`HumanEvalXTask`.

    Raises:
        FileNotFoundError: If ``data_path`` does not exist.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"HumanEval-X Java split not found at {data_path}. Download it with:\n"
            "  HF_ENDPOINT=https://hf-mirror.com python -c \"from huggingface_hub import "
            "snapshot_download; snapshot_download('THUDM/humaneval-x', repo_type='dataset', "
            "local_dir='models/humaneval-x', allow_patterns=['data/java/data/humaneval.jsonl'])\""
        )
    wanted = set(task_ids) if task_ids else None
    tasks: List[HumanEvalXTask] = []
    with open(data_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            task_id = str(record.get("task_id") or record.get("id") or "")
            if wanted is not None and task_id not in wanted:
                continue
            tasks.append(
                HumanEvalXTask(
                    task_id=task_id,
                    prompt=str(record.get("prompt", "")),
                    declaration=str(record.get("declaration", "")),
                    canonical_solution=str(record.get("canonical_solution", "")),
                    java_test=_test_with_declaration_imports(
                        str(record.get("declaration", "")), str(record.get("test", ""))
                    ),
                    text=str(record.get("text", "")),
                )
            )
            if limit is not None and len(tasks) >= limit:
                break
    logger.info("Loaded %d HumanEval-X Java tasks from %s", len(tasks), data_path)
    return tasks


def _load_jsonl_by_task_id(data_path: str) -> Dict[str, Dict]:
    """Load one split indexed by its language-independent task suffix."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"HumanEval-X split not found: {data_path}")
    records: Dict[str, Dict] = {}
    with open(data_path, "r", encoding="utf-8") as handle:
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


def load_humaneval_x_python_to_java(
    java_path: str,
    python_path: str,
    limit: Optional[int] = None,
    task_ids: Optional[Sequence[str]] = None,
) -> List[HumanEvalXTask]:
    """Join Python source and Java harness records by HumanEval-X task ID.

    The model input is the Python prompt plus its canonical implementation.
    Java target code and tests are retained only for target-interface guidance
    and execution-based evaluation; the Java solution is never included in the
    source text.
    """
    java_records = _load_jsonl_by_task_id(java_path)
    python_records = _load_jsonl_by_task_id(python_path)
    missing_python = sorted(set(java_records) - set(python_records))
    if missing_python:
        raise ValueError(
            f"Python HumanEval-X split is missing {len(missing_python)} Java task IDs "
            f"(first: {missing_python[0]})"
        )
    wanted = {task_id.rsplit("/", 1)[-1] for task_id in task_ids} if task_ids else None
    joined = []
    for split_key, record in java_records.items():
        task_id = str(record.get("task_id") or record.get("id") or "")
        if wanted is not None and split_key not in wanted:
            continue
        py = python_records[split_key]
        source = str(py.get("prompt", "")) + str(py.get("canonical_solution", ""))
        if not source.strip():
            raise ValueError(f"empty Python source for HumanEval-X task {task_id}")
        declaration = str(record.get("declaration", ""))
        java_test = _test_with_declaration_imports(
            declaration, str(record.get("test", ""))
        )
        joined.append(
            HumanEvalXTask(
                task_id=task_id,
                prompt=source,
                declaration=declaration,
                canonical_solution=str(record.get("canonical_solution", "")),
                java_test=java_test,
                text=str(record.get("text", "")),
                python_source=source,
            )
        )
        if limit is not None and len(joined) >= limit:
            break
    if wanted is not None and wanted - {task.task_id.rsplit("/", 1)[-1] for task in joined}:
        raise ValueError("one or more requested HumanEval-X task IDs were not found")
    return joined


def _has_method_definition(code: str, method_name: str) -> bool:
    """Report whether ``code`` defines ``method_name`` with a real body."""
    if not method_name:
        return False
    return bool(
        re.search(
            rf"\b{re.escape(method_name)}\s*\([^)]*\)\s*(?:throws\s+[\w, ]+\s*)?\{{",
            code,
        )
    )


def _extract_class_body(code: str) -> Optional[str]:
    """Return the text between the outermost braces of a class declaration."""
    start = code.find("{")
    end = code.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return code[start + 1:end]


def build_candidate_attempts(task: HumanEvalXTask, generated: str) -> List[str]:
    """
    Build candidate Java programs to verify for one generation.

    The first attempt uses the generation as-is; the second splices its content
    into the benchmark declaration when the signature is missing or wrong.

    Args:
        task: The HumanEval-X task.
        generated: Model output (may contain a fenced code block).

    Returns:
        Ordered list of candidate programs to try.
    """
    from semtrans.utils.java_runner import extract_java_code

    code = extract_java_code(generated) if generated else ""
    attempts: List[str] = []
    if code.strip():
        attempts.append(code)

    method = task.method_name
    if method and not _has_method_definition(code, method):
        body = _extract_class_body(code) if "class " in code else code
        if body and body.strip():
            attempts.append(f"{task.declaration}\n{body}\n}}")

    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for attempt in attempts:
        key = attempt.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(attempt)
    return unique


def verify_humaneval_x(
    task: HumanEvalXTask, generated: str, compile_timeout: float = 60, run_timeout: float = 20
) -> JavaTestResult:
    """
    Verify a generation against a HumanEval-X task with real compilation.

    Args:
        task: The task.
        generated: Model output.

    Returns:
        The result of the first candidate that compiles far enough to run, or of
        the last attempt when none succeed.
    """
    attempts = build_candidate_attempts(task, generated)
    if not attempts:
        return JavaTestResult(
            success=False,
            error_type="invalid_output",
            message="model produced no Java code",
        )
    last: Optional[JavaTestResult] = None
    for attempt in attempts:
        result = run_java_main_test(
            attempt, task.java_test, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
        if result.success:
            return result
        last = result
        if result.error_type != COMPILATION_ERROR:
            # The candidate compiled but failed tests: other attempts with the
            # same semantics will fail too, so stop here.
            return result
    assert last is not None
    return last


def reference_sanity_check(tasks: Sequence[HumanEvalXTask]) -> Dict[str, object]:
    """
    Run the canonical solutions through the harness.

    This is a self-test of the evaluation pipeline: if the canonical solutions do
    not pass, the harness is wrong and no model score can be trusted.

    Args:
        tasks: Tasks to check.

    Returns:
        Dictionary with ``total``, ``passed`` and the ids of failing tasks.
    """
    passed = 0
    failing: List[str] = []
    for task in tasks:
        result = run_java_main_test(task.reference_solution(), task.java_test)
        if result.success:
            passed += 1
        else:
            failing.append(task.task_id)
    return {"total": len(tasks), "passed": passed, "failing": failing}
