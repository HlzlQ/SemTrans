"""Adapters for the locally supplied TransCoder and CodeNet benchmarks.

TransCoder keeps the distributed differential test driver and reference method;
only the method signature is sent to the translator. CodeNet uses each Python
submission's own stdin/stdout files: submission IDs across languages are not
parallel-pair IDs and are never joined by filename order.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional


def load_codenet(root: str, limit: Optional[int] = None, language: str = "Python") -> List[Dict]:
    """Load complete programs with their supplied single stdin/stdout pair."""
    folder = Path(root) / language
    extension = {"Python": ".py", "Java": ".java"}[language]
    files = sorted((folder / "Code").glob(f"*{extension}"))
    if not files:
        raise FileNotFoundError(f"no {language} programs found under {folder}")
    tasks = []
    for path in files:
        input_path = folder / "TestCases" / f"{path.stem}_in.txt"
        output_path = folder / "TestCases" / f"{path.stem}_out.txt"
        if not input_path.is_file() or not output_path.is_file():
            raise FileNotFoundError(f"missing stdin/stdout test for {path}")
        source = path.read_text(encoding="utf-8")
        if not source.strip():
            raise ValueError(f"empty reference program: {path}")
        tasks.append({
            "id": f"CodeNet/{language}/{path.stem}",
            "source_code": source,
            "reference_code": source,
            "reference_language": language,
            "interface_mode": "stdio",
            "target_interface": "A complete Java Main class with public static void main(String[] args); read stdin and write stdout.",
            "stdio_tests": [{
                "name": path.stem,
                "stdin": input_path.read_text(encoding="utf-8"),
                "stdout": output_path.read_text(encoding="utf-8"),
            }],
            "test_count": 1,
            "test_count_kind": "stdin_stdout_files",
        })
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


_GOLD_SIGNATURE = re.compile(
    r"(?m)^\s*((?:(?:public|protected|private|static|final)\s+)*"
    r"[\w<>\[\], ?]+\s+)f_gold\s*(\([^)]*\))\s*\{"
)
_RESULT_LINE = 'System.out.println("#Results:" + n_success + ", " + param0.size());'


def load_transcoder(root: str, limit: Optional[int] = None) -> List[Dict]:
    """Load precisely the tasks with shipped Java differential test drivers."""
    root_path = Path(root)
    rows = {}
    with (root_path / "testable_samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row["id"])
            if task_id in rows:
                raise ValueError(f"duplicate TransCoder task ID {task_id}")
            rows[task_id] = row
    harnesses = sorted((root_path / "transcoder_evaluation_gfg" / "java").glob("*.java"))
    if not harnesses:
        raise FileNotFoundError(f"no TransCoder Java harnesses under {root_path}")
    tasks = []
    for path in harnesses:
        if path.stem not in rows:
            raise ValueError(f"no Python source for TransCoder Java harness {path.stem}")
        row = rows[path.stem]
        harness = path.read_text(encoding="utf-8")
        # This unused import requires JavaFX, which is not part of the JDK.
        harness = harness.replace("import javafx.util.Pair;", "")
        if re.search(r"\bPair\b", harness):
            raise ValueError(f"JavaFX Pair is actually used in {path.stem}")
        signature = _GOLD_SIGNATURE.search(harness)
        if not signature or harness.count("//TOFILL") != 1 or _RESULT_LINE not in harness:
            raise ValueError(f"unsupported TransCoder harness structure: {path}")
        target_signature = signature.group(1).strip() + " f_filled" + signature.group(2)
        target_signature = re.sub(r"\b(?:private|protected)\b", "public", target_signature)
        header = re.search(r"\b(?:public\s+)?class\s+\w+\s*\{", harness)
        if not header:
            raise ValueError(f"missing harness class in {path}")
        reference_members = harness[header.end():harness.index("//TOFILL")]
        # Candidate methods live in a separate class instead of the original
        # enclosing test class, so their interface must be callable by Main.
        reference_members = reference_members.replace(
            signature.group(0),
            re.sub(r"\b(?:private|protected)\b", "public", signature.group(0)),
            1,
        )
        imports = "\n".join(re.findall(r"(?m)^import[^;]+;", harness))
        reference_code = (
            imports + "\nclass Solution {\n"
            + re.sub(r"\bf_gold\b", "f_filled", reference_members) + "\n}"
        )
        java_test = harness[:header.start()] + "public class Main {" + harness[header.end():]
        java_test = java_test.replace("//TOFILL", "")
        java_test = re.sub(r"\bf_filled\s*\(", "new Solution().f_filled(", java_test)
        java_test = java_test.replace(
            _RESULT_LINE,
            'if (param0.size() == 0 || n_success != param0.size()) '
            '{ throw new AssertionError("TransCoder tests failed: " + n_success + "/" + param0.size()); }\n'
            + _RESULT_LINE,
        )
        count = len(re.findall(r"\bparam0\.add\s*\(", java_test))
        if count <= 0:
            raise ValueError(f"empty TransCoder tests for {path.stem}")
        tasks.append({
            "id": f"TransCoder/{path.stem}",
            "source_code": str(row["python"]),
            "reference_code": reference_code,
            "reference_language": "Java",
            "java_test": java_test,
            "target_interface": target_signature + "; inside class Solution (no main method).",
            "interface_mode": "function",
            "test_count": count,
            "test_count_kind": "shipped_differential_cases",
        })
        if limit is not None and len(tasks) >= limit:
            break
    return tasks
