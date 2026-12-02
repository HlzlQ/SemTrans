import json

import pytest

from semtrans.utils.humaneval_x import (
    load_humaneval_x_java,
    load_humaneval_x_python_to_java,
)


def _write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def test_python_java_splits_are_joined_by_task_id_without_target_leakage(tmp_path):
    java_path = tmp_path / "java.jsonl"
    python_path = tmp_path / "python.jsonl"
    _write_jsonl(
        java_path,
        [{
            "task_id": "Java/0",
            "prompt": "Java target prompt",
            "declaration": "class Solution { public int f(int x) {",
            "canonical_solution": "return x; } }",
            "test": "public class Main {}",
        }],
    )
    _write_jsonl(
        python_path,
        [{
            "task_id": "Python/0",
            "prompt": "def f(x):\n",
            "canonical_solution": "    return x + 1\n",
        }],
    )

    tasks = load_humaneval_x_python_to_java(str(java_path), str(python_path))
    assert len(tasks) == 1
    assert tasks[0].task_id == "Java/0"
    assert tasks[0].python_source == "def f(x):\n    return x + 1\n"
    assert "Java target prompt" not in tasks[0].python_source
    assert "return x;" not in tasks[0].python_source


def test_java_declaration_imports_are_visible_to_benchmark_main(tmp_path):
    java_path = tmp_path / "java.jsonl"
    python_path = tmp_path / "python.jsonl"
    _write_jsonl(
        java_path,
        [{
            "task_id": "Java/0",
            "declaration": "import java.security.*;\nclass Solution { public int f() throws NoSuchAlgorithmException {",
            "canonical_solution": "return 1; } }",
            "test": "public class Main { public static void main(String[] a) throws NoSuchAlgorithmException {}}",
        }],
    )
    _write_jsonl(
        python_path,
        [{"task_id": "Python/0", "prompt": "def f():\n", "canonical_solution": "    return 1\n"}],
    )

    task = load_humaneval_x_python_to_java(str(java_path), str(python_path))[0]
    assert task.java_test.startswith("import java.security.*;")

    java_task = load_humaneval_x_java(str(java_path))[0]
    assert java_task.java_test.startswith("import java.security.*;")


def test_python_java_split_join_rejects_missing_ids_and_duplicate_ids(tmp_path):
    java_path = tmp_path / "java.jsonl"
    python_path = tmp_path / "python.jsonl"
    _write_jsonl(java_path, [{"task_id": "Java/0", "test": ""}])
    _write_jsonl(python_path, [{"task_id": "Python/1", "prompt": "def f():"}])
    with pytest.raises(ValueError, match="missing 1 Java task IDs"):
        load_humaneval_x_python_to_java(str(java_path), str(python_path))

    _write_jsonl(
        python_path,
        [
            {"task_id": "Java/0", "prompt": "a"},
            {"task_id": "Java/0", "prompt": "b"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        load_humaneval_x_python_to_java(str(java_path), str(python_path))
