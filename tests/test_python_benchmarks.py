"""Tests for Java-to-Python benchmark loading, prompting, and real execution."""

import json
from argparse import Namespace

import pytest

from semtrans.prompts import JAVA_PYTHON_DIRECT_PROMPT
from semtrans.utils.baselines import DirectTranslator
from semtrans.utils.evaluation import verify_python_prediction
from semtrans.utils.python_benchmarks import (
    load_codenet_java_to_python,
    load_humaneval_x_java_to_python,
    load_transcoder_java_to_python,
)
from scripts.evaluate import _build_translator, load_tasks


def _write_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _humaneval_fixture(root):
    java_path = root / "java.jsonl"
    python_path = root / "python.jsonl"
    _write_jsonl(java_path, {
        "task_id": "Java/0",
        "prompt": "class Solution { public int add(int a, int b) {\n",
        "canonical_solution": "return a + b; } }",
    })
    _write_jsonl(python_path, {
        "task_id": "Python/0",
        "prompt": "def add(a, b):\n",
        "canonical_solution": "    return a + b\n",
        "declaration": "def add(a, b):\n",
        "test": "def check(add):\n    assert add(1, 2) == 3\n    assert add(-1, 1) == 0\ncheck(add)",
    })
    return java_path, python_path


def _transcoder_fixture(root):
    directory = root / "transcoder_evaluation_gfg/python"
    directory.mkdir(parents=True)
    (root / "testable_samples.jsonl").write_text(json.dumps({
        "id": "ADD_ONE", "java": "static int addOne(int x) { return x + 1; }",
        "python": "def addOne(x): return x + 1",
    }) + "\n", encoding="utf-8")
    (directory / "ADD_ONE.py").write_text('''
def f_gold(x):
    return x + 1

#TOFILL

if __name__ == '__main__':
    param = [(1,), (5,)]
    n_success = 0
    for i, parameters_set in enumerate(param):
        if f_filled(*parameters_set) == f_gold(*parameters_set):
            n_success += 1
    print("#Results: %i, %i" % (n_success, len(param)))
''', encoding="utf-8")


def _codenet_fixture(root):
    code = root / "Java/Code"
    cases = root / "Java/TestCases"
    code.mkdir(parents=True)
    cases.mkdir()
    (code / "s1.java").write_text(
        "import java.util.*; class Main { public static void main(String[] args) { "
        "Scanner s = new Scanner(System.in); System.out.println(s.nextInt() + 1); } }",
        encoding="utf-8",
    )
    (cases / "s1_in.txt").write_text("2\n", encoding="utf-8")
    (cases / "s1_out.txt").write_text("3\n", encoding="utf-8")


def test_humaneval_java_to_python_pairs_by_id_and_executes_tests(tmp_path):
    java_path, python_path = _humaneval_fixture(tmp_path)
    task = load_humaneval_x_java_to_python(str(java_path), str(python_path))[0]
    assert task["id"] == "Java/0"
    assert task["source_language"] == "Java"
    assert task["target_interface"] == "def add(a, b):\n"
    assert task["test_count"] == 2
    assert verify_python_prediction(task["reference_code"], task).success
    verdict = verify_python_prediction("def add(a, b):\n    return a - b", task)
    assert not verdict.success and verdict.error_type == "test_failure"


def test_transcoder_python_driver_rejects_wrong_candidate(tmp_path):
    _transcoder_fixture(tmp_path)
    task = load_transcoder_java_to_python(str(tmp_path))[0]
    assert task["source_code"].startswith("static int addOne")
    assert task["target_interface"].startswith("def f_filled(x):")
    assert task["test_count"] == 2
    assert verify_python_prediction(task["reference_code"], task).success
    verdict = verify_python_prediction("def f_filled(x):\n    return x + 2", task)
    assert not verdict.success and verdict.error_type == "test_failure"
    assert "TransCoder tests failed: 0/2" in verdict.stderr


def test_codenet_python_stdio_requires_correct_program(tmp_path):
    _codenet_fixture(tmp_path)
    task = load_codenet_java_to_python(str(tmp_path))[0]
    assert task["id"] == "CodeNet/Java/s1"
    assert task["interface_mode"] == "stdio"
    assert verify_python_prediction("print(int(input()) + 1)", task).success
    verdict = verify_python_prediction("print(int(input()) + 2)", task)
    assert not verdict.success and verdict.error_type == "test_failure"


def test_java_to_python_direct_prompt_covers_function_and_stdio():
    translator = DirectTranslator.__new__(DirectTranslator)
    translator.target_language = "python"
    translator.use_chat_template = False
    translator.prompt_template = JAVA_PYTHON_DIRECT_PROMPT
    translator.interface_mode = "free_function"
    translator.target_interface = "def f_filled(x):"
    prompt = translator._render("static int f(int x) { return x; }")
    assert "Python 3" in prompt and "def f_filled(x):" in prompt
    translator.interface_mode = "stdio"
    translator.target_interface = "A complete Python 3 program."
    prompt = translator._render("class Main {}")
    assert "reads stdin and writes stdout" in prompt
    assert "Include the program entry point" in prompt


def test_python_cli_loader_dispatches_all_benchmarks(tmp_path):
    java_path, python_path = _humaneval_fixture(tmp_path / "he")
    name, tasks = load_tasks(Namespace(
        benchmark="humaneval_x", target_language="python", limit=1,
        humaneval_x_path=str(java_path), humaneval_x_python_path=str(python_path),
    ))
    assert name == "humaneval_x" and tasks[0]["id"] == "Java/0"

    _transcoder_fixture(tmp_path / "tc")
    name, tasks = load_tasks(Namespace(
        benchmark="transcoder", target_language="python", transcoder_path=str(tmp_path / "tc"), limit=1,
    ))
    assert name == "transcoder" and len(tasks) == 1

    _codenet_fixture(tmp_path / "cn")
    name, tasks = load_tasks(Namespace(
        benchmark="codenet", target_language="python", codenet_path=str(tmp_path / "cn"), limit=1,
    ))
    assert name == "codenet" and tasks[0]["interface_mode"] == "stdio"


def test_python_target_rejects_non_direct_methods():
    args = Namespace(target_language="python", method="semtrans")
    with pytest.raises(ValueError, match="supports --method direct"):
        _build_translator(args)
