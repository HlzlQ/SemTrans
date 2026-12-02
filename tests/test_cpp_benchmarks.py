"""Tests for Python-to-C++ benchmark loading, prompting, and real execution."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from semtrans.prompts import CPP_DIRECT_PROMPT
from semtrans.stages.stage2_cpp import CppStructuredReasoning
from semtrans.utils.baselines import CoTTranslator, DirectTranslator
from semtrans.utils.cpp_benchmarks import (
    load_codenet_cpp,
    load_humaneval_x_python_to_cpp,
    load_transcoder_cpp,
)
from semtrans.utils.cpp_runner import cpp_available
from semtrans.utils.evaluation import evaluate_translation, verify_cpp_prediction
from scripts.evaluate import load_tasks, main


def _write_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _humaneval_fixture(root):
    cpp_path = root / "cpp.jsonl"
    python_path = root / "python.jsonl"
    _write_jsonl(cpp_path, {
        "task_id": "CPP/0",
        "prompt": "C++ target prompt must not leak",
        "declaration": "#include <bits/stdc++.h>\nusing namespace std;\nint add(int a, int b){",
        "canonical_solution": "return a + b;\n}",
        "test": "#include <assert.h>\nint main(){ assert(add(1, 2) == 3); assert(add(-2, 5) == 3); }",
    })
    _write_jsonl(python_path, {
        "task_id": "Python/0",
        "prompt": "def add(a, b):\n",
        "canonical_solution": "    return a + b\n",
    })
    return cpp_path, python_path


def _transcoder_fixture(root):
    directory = root / "transcoder_evaluation_gfg/cpp"
    directory.mkdir(parents=True)
    (root / "testable_samples.jsonl").write_text(json.dumps({
        "id": "ADD_ONE", "python": "def addOne(x): return x+1", "cpp": "unused",
    }) + "\n", encoding="utf-8")
    (directory / "ADD_ONE.cpp").write_text('''
#include <iostream>
#include <vector>
using namespace std;
int f_gold(int x) { return x == 0 ? 1 : 1 + f_gold(x-1); }
//TOFILL
int main() {
    int n_success = 0;
    vector<int> param0 {1,5};
    for(int i = 0; i < param0.size(); ++i) {
        if(f_filled(param0[i]) == f_gold(param0[i])) n_success++;
    }
    cout << "#Results:" << " " << n_success << ", " << param0.size();
    return 0;
}
''', encoding="utf-8")


def _codenet_fixture(root):
    code = root / "Python/Code"
    cases = root / "Python/TestCases"
    code.mkdir(parents=True)
    cases.mkdir()
    (code / "s1.py").write_text("print(int(input())+1)", encoding="utf-8")
    (cases / "s1_in.txt").write_text("2\n", encoding="utf-8")
    (cases / "s1_out.txt").write_text("3\n", encoding="utf-8")


def test_humaneval_cpp_pairs_by_id_without_target_leakage(tmp_path):
    cpp_path, python_path = _humaneval_fixture(tmp_path)
    tasks = load_humaneval_x_python_to_cpp(str(cpp_path), str(python_path))
    assert len(tasks) == 1
    task = tasks[0]
    assert task["id"] == "CPP/0"
    assert task["source_code"] == "def add(a, b):\n    return a + b\n"
    assert "C++ target prompt" not in task["source_code"]
    assert task["interface_mode"] == "free_function"
    assert task["test_count"] == 2


def test_humaneval_cpp_rejects_missing_and_duplicate_ids(tmp_path):
    cpp_path, python_path = _humaneval_fixture(tmp_path)
    _write_jsonl(python_path, {"task_id": "Python/1", "prompt": "def other(): pass"})
    with pytest.raises(ValueError, match=r"missing 1 C\+\+ task IDs"):
        load_humaneval_x_python_to_cpp(str(cpp_path), str(python_path))

    python_path.write_text(
        json.dumps({"task_id": "Python/0", "prompt": "a"}) + "\n"
        + json.dumps({"task_id": "Python/0", "prompt": "b"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        load_humaneval_x_python_to_cpp(str(cpp_path), str(python_path))


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_humaneval_cpp_reference_body_fallback_and_wrong_solution(tmp_path):
    cpp_path, python_path = _humaneval_fixture(tmp_path)
    task = load_humaneval_x_python_to_cpp(str(cpp_path), str(python_path))[0]
    assert verify_cpp_prediction(task["reference_code"], task).success
    assert verify_cpp_prediction("return a + b;", task).success
    wrong = task["reference_code"].replace("return a + b", "return a - b")
    verdict = verify_cpp_prediction(wrong, task)
    assert not verdict.success
    assert verdict.error_type == "test_failure"


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_transcoder_cpp_counter_mismatch_is_a_real_failure(tmp_path):
    _transcoder_fixture(tmp_path)
    task = load_transcoder_cpp(str(tmp_path))[0]
    assert task["test_count"] == 2
    assert "f_gold" not in task["source_code"]
    assert "return x+1" not in task["target_interface"]
    assert verify_cpp_prediction(task["reference_code"], task).success
    wrong = "int f_filled(int x) { return x+2; }"
    verdict = verify_cpp_prediction(wrong, task)
    assert not verdict.success
    assert verdict.error_type == "test_failure"
    assert "TransCoder tests failed: 0/2" in verdict.stderr


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_codenet_cpp_stdio_requires_main_and_correct_output(tmp_path):
    _codenet_fixture(tmp_path)
    task = load_codenet_cpp(str(tmp_path))[0]
    correct = "#include <iostream>\nint main(){ int x; std::cin >> x; std::cout << x+1 << '\\n'; }"
    wrong = correct.replace("x+1", "x+2")
    assert verify_cpp_prediction(correct, task).success
    verdict = verify_cpp_prediction(wrong, task)
    assert not verdict.success and verdict.error_type == "test_failure"
    assert verify_cpp_prediction("int add(int x){ return x+1; }", task).error_type == "invalid_output"


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_generic_cpp_evaluation_reports_real_metrics(tmp_path):
    _codenet_fixture(tmp_path)
    task = load_codenet_cpp(str(tmp_path))[0]
    correct = "#include <iostream>\nint main(){ int x; std::cin >> x; std::cout << x+1; }"
    metrics = evaluate_translation([correct], [task], language="cpp")
    assert metrics["ca@1"] == 1.0
    assert metrics["passed"] == 1


def test_cpp_prompts_cover_free_functions_and_stdio_for_every_method():
    structured = CppStructuredReasoning.__new__(CppStructuredReasoning)
    structured.use_chat_template = False
    structured.interface_mode = "free_function"
    structured.target_interface = "int f_filled(int x);"
    prompt = structured.render_prompt("def f(x): return x+1")
    assert "C++17" in prompt and "namespace scope" in prompt
    assert "int f_filled(int x);" in prompt
    assert "class Solution" not in prompt

    for cls in (DirectTranslator, CoTTranslator):
        translator = cls.__new__(cls)
        translator.target_language = "cpp"
        translator.use_chat_template = False
        translator.prompt_template = CPP_DIRECT_PROMPT
        translator.interface_mode = "stdio"
        translator.target_interface = "A complete C++17 program with int main()."
        prompt = translator._render("print(input())")
        assert "C++" in prompt and "int main()" in prompt
        assert "Java" not in prompt


def test_glm_direct_api_prompt_extraction_and_token_usage():
    from types import SimpleNamespace
    from semtrans.utils.baselines import GlmDirectTranslator

    class Messages:
        def create(self, **kwargs):
            assert kwargs["model"] == "glm-test"
            assert "C++17" in kwargs["messages"][0]["content"]
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="```cpp\nint f_filled(int x){return x+1;}\n```")],
                usage=SimpleNamespace(input_tokens=123, output_tokens=45),
            )

    translator = GlmDirectTranslator.__new__(GlmDirectTranslator)
    translator.client = SimpleNamespace(messages=Messages())
    translator.model_path = "glm-test"
    translator.temperature = 0.0
    translator.interface_mode = "free_function"
    translator.target_interface = "int f_filled(int x);"
    result = translator.batch_translate(["def f(x): return x+1"], max_length=100)[0]
    assert "int f_filled" in result["target_code"]
    assert result["prompt_tokens"] == 123
    assert result["completion_tokens"] == 45


def test_evaluation_cli_loader_dispatches_all_cpp_benchmarks(tmp_path):
    cpp_path, python_path = _humaneval_fixture(tmp_path / "he")
    name, tasks = load_tasks(Namespace(
        benchmark="humaneval_x", target_language="cpp", limit=1,
        humaneval_x_cpp_path=str(cpp_path), humaneval_x_python_path=str(python_path),
    ))
    assert name == "humaneval_x" and tasks[0]["id"] == "CPP/0"

    _transcoder_fixture(tmp_path / "tc")
    name, tasks = load_tasks(Namespace(
        benchmark="transcoder", target_language="cpp", transcoder_path=str(tmp_path / "tc"), limit=1,
    ))
    assert name == "transcoder" and len(tasks) == 1

    _codenet_fixture(tmp_path / "cn")
    name, tasks = load_tasks(Namespace(
        benchmark="codenet", target_language="cpp", codenet_path=str(tmp_path / "cn"), limit=1,
    ))
    assert name == "codenet" and tasks[0]["interface_mode"] == "stdio"


def test_cpp_cli_rejects_d2_tasks(tmp_path):
    with pytest.raises(ValueError, match="supports humaneval_x"):
        load_tasks(Namespace(benchmark="d2", target_language="cpp", d2_path=str(tmp_path)))


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_evaluation_cli_runs_cpp_end_to_end_without_a_model(tmp_path, monkeypatch):
    _codenet_fixture(tmp_path / "cn")
    output_dir = tmp_path / "out"

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

    class FakeTranslator:
        tokenizer = Tokenizer()

        def _render(self, source_code):
            return source_code

        def batch_translate(self, source_codes, batch_size, max_length):
            return [{
                "target_code": "#include <iostream>\nint main(){ int x; std::cin >> x; std::cout << x+1; }",
                "full_output": "complete C++ program",
            } for _ in source_codes]

    monkeypatch.setattr("scripts.evaluate._build_translator", lambda args: FakeTranslator())
    exit_code = main([
        "--model_path", "fake", "--method", "direct", "--benchmark", "codenet",
        "--target_language", "cpp", "--codenet_path", str(tmp_path / "cn"),
        "--output_dir", str(output_dir),
    ])
    assert exit_code == 0
    metrics_path = output_dir / "codenet_cpp_direct_fake_seed42_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["target_language"] == "cpp"
    assert metrics["ca@1"] == 1.0
    assert metrics["cpp_tool"]
    assert (output_dir / "codenet_cpp_direct_fake_seed42_results.jsonl").is_file()


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_reflexion_cli_runs_one_feedback_repair(tmp_path, monkeypatch):
    _codenet_fixture(tmp_path / "cn")
    output_dir = tmp_path / "out"

    class Tokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

    class FakeTranslator:
        tokenizer = Tokenizer()

        def _render(self, source_code):
            return source_code

        def batch_translate(self, source_codes, batch_size, max_length):
            return [{
                "target_code": "#include <iostream>\nint main(){ int x; std::cin >> x; std::cout << x+2; }",
                "full_output": "wrong C++",
            } for _ in source_codes]

        def repair(self, source_code, current_code, feedback, max_new_tokens):
            assert "expected stdout" in feedback
            return {
                "target_code": "#include <iostream>\nint main(){ int x; std::cin >> x; std::cout << x+1; }",
                "full_output": "repaired C++",
            }

    monkeypatch.setattr("scripts.evaluate._build_translator", lambda args: FakeTranslator())
    exit_code = main([
        "--model_path", "fake", "--method", "reflexion", "--benchmark", "codenet",
        "--target_language", "cpp", "--codenet_path", str(tmp_path / "cn"),
        "--output_dir", str(output_dir),
    ])
    assert exit_code == 0
    metrics = json.loads((output_dir / "codenet_cpp_reflexion_fake_seed42_metrics.json").read_text())
    assert metrics["ca@1"] == 1.0
    assert metrics["max_feedback_rounds"] == 1
    assert metrics["total_generation_attempts"] == 2
    row = json.loads((output_dir / "codenet_cpp_reflexion_fake_seed42_results.jsonl").read_text())
    assert row["generation_attempts"] == 2
    assert "x+2" in row["initial_prediction"]
    assert "x+1" in row["repair_prediction"]


def test_local_cpp_special_reference_cases():
    root = Path(__file__).resolve().parents[1] / "evaluation_dataset"
    cpp_path = root / "ZhipuAI/humaneval-x/data/cpp/data/humaneval.jsonl"
    if not cpp_path.exists():
        pytest.skip("local HumanEval-X artifacts unavailable")
    tasks = load_humaneval_x_python_to_cpp(
        str(cpp_path),
        str(root / "ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl"),
        task_ids=["CPP/22", "CPP/38", "CPP/137", "CPP/162"],
    )
    assert len(tasks) == 4
    for task in tasks:
        verdict = verify_cpp_prediction(task["reference_code"], task)
        assert verdict.success, f"{task['id']}: {verdict.short_message()}"


def test_local_cpp_benchmark_counts_and_source_shapes():
    root = Path(__file__).resolve().parents[1] / "evaluation_dataset"
    if not (root / "TransCoder_cleaned/testable_samples.jsonl").exists():
        pytest.skip("local benchmark artifacts unavailable")
    humaneval = load_humaneval_x_python_to_cpp(
        str(root / "ZhipuAI/humaneval-x/data/cpp/data/humaneval.jsonl"),
        str(root / "ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl"),
    )
    transcoder = load_transcoder_cpp(str(root / "TransCoder_cleaned"))
    codenet = load_codenet_cpp(str(root / "codenet"))
    assert (len(humaneval), len(transcoder), len(codenet)) == (164, 466, 200)
    assert all(task["test_count"] > 0 and task["source_code"].strip()
               for task in humaneval + transcoder + codenet)
