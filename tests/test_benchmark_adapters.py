"""Exercise real Java test failures and the supplied benchmark interfaces."""

import json
from pathlib import Path
from argparse import Namespace

import pytest

from semtrans.prompts import build_cot_translation_prompt, build_translation_prompt
from semtrans.utils.baselines import DIRECT_PROMPT
from semtrans.prompts import adapt_target_interface
from semtrans.utils.benchmarks import load_codenet, load_transcoder
from semtrans.utils.evaluation import verify_java_prediction
from semtrans.utils.java_runner import java_available, run_java_stdio_tests
from scripts.evaluate import load_tasks


def test_codenet_loader_uses_source_submission_tests_without_cross_language_join(tmp_path):
    code = tmp_path / "Python/Code"
    cases = tmp_path / "Python/TestCases"
    code.mkdir(parents=True)
    cases.mkdir()
    (code / "s1.py").write_text("print(int(input())+1)")
    (cases / "s1_in.txt").write_text("2\n")
    (cases / "s1_out.txt").write_text("3\n")
    tasks = load_codenet(str(tmp_path))
    assert len(tasks) == 1
    assert tasks[0]["id"] == "CodeNet/Python/s1"
    assert tasks[0]["stdio_tests"][0]["stdout"] == "3\n"
    (cases / "s1_out.txt").unlink()
    with pytest.raises(FileNotFoundError):
        load_codenet(str(tmp_path))


@pytest.mark.skipif(not java_available(), reason="JDK required")
def test_stdio_verifier_requires_correct_output_and_a_real_main():
    tests = [{"stdin": "2\n", "stdout": "3\n"}, {"stdin": "5\n", "stdout": "6\n"}]
    correct = '''public class Main {
        public static void main(String[] args) {
            java.util.Scanner s = new java.util.Scanner(System.in);
            System.out.println(s.nextInt()+1);
        }
    }'''
    assert run_java_stdio_tests(correct, tests).success
    assert not run_java_stdio_tests(correct.replace("+1", "+2"), tests).success
    assert not run_java_stdio_tests(correct, []).success
    assert not run_java_stdio_tests("class Solution {}", tests).success


@pytest.mark.skipif(not java_available(), reason="JDK required")
def test_stdio_preserves_static_imports_and_accepts_final_main():
    code = '''import static java.lang.System.out;
public class Main {
    public static final void main(String[] args) { out.println("ok"); }
}'''
    assert run_java_stdio_tests(code, [{"stdin": "", "stdout": "ok\n"}]).success


def test_all_prompt_methods_use_the_program_interface_without_rewriting_source():
    source = "# class Solution {\nprint(input())"
    for prompt in (
        build_translation_prompt(source, interface_mode="stdio"),
        build_cot_translation_prompt(source, interface_mode="stdio"),
        adapt_target_interface(DIRECT_PROMPT, "stdio").replace("{source_code}", source),
    ):
        assert "Do NOT add a main" not in prompt
        assert "Do not add a main" not in prompt
        assert "class named `Main`" in prompt
        assert source in prompt


def _transcoder_fixture(root):
    directory = root / "transcoder_evaluation_gfg/java"
    directory.mkdir(parents=True)
    (root / "testable_samples.jsonl").write_text(json.dumps({
        "id": "ADD_ONE", "python": "def addOne(x): return x+1", "java": "unused",
    }) + "\n")
    (directory / "ADD_ONE.java").write_text('''
import java.util.*;
import javafx.util.Pair;
public class ADD_ONE {
static int f_gold(int x) { return x+1; }
//TOFILL
public static void main(String[] args) {
    int n_success = 0;
    List<Integer> param0 = new ArrayList<>();
    param0.add(1); param0.add(5);
    for (int i=0; i<param0.size(); ++i) {
        if (f_filled(param0.get(i)) == f_gold(param0.get(i))) n_success++;
    }
    System.out.println("#Results:" + n_success + ", " + param0.size());
}
}
''')


@pytest.mark.skipif(not java_available(), reason="JDK required")
def test_transcoder_counter_mismatch_is_a_failure_not_successful_exit(tmp_path):
    _transcoder_fixture(tmp_path)
    task = load_transcoder(str(tmp_path))[0]
    assert task["test_count"] == 2
    assert "f_gold" not in task["source_code"]
    assert "return x+1" not in task["target_interface"]
    assert "javafx" not in task["java_test"]
    assert verify_java_prediction(task["reference_code"], task).success
    wrong = "class Solution { public int f_filled(int x) { return x+2; } }"
    verdict = verify_java_prediction(wrong, task)
    assert not verdict.success
    assert verdict.error_type == "test_failure"


def test_local_benchmark_counts_and_source_shapes():
    root = Path(__file__).resolve().parents[1] / "evaluation_dataset"
    if not (root / "TransCoder_cleaned/testable_samples.jsonl").exists():
        pytest.skip("local benchmark artifacts unavailable")
    transcoder = load_transcoder(str(root / "TransCoder_cleaned"))
    codenet = load_codenet(str(root / "codenet"))
    assert len(transcoder) == 482
    assert len(codenet) == 200
    assert all(task["test_count"] > 0 and task["source_code"].strip() for task in transcoder + codenet)


def test_transcoder_private_reference_gets_a_callable_candidate_interface(tmp_path):
    _transcoder_fixture(tmp_path)
    path = tmp_path / "transcoder_evaluation_gfg/java/ADD_ONE.java"
    path.write_text(path.read_text().replace("static int f_gold", "private static int f_gold"))
    task = load_transcoder(str(tmp_path))[0]
    assert "public static int f_filled" in task["reference_code"]
    assert task["target_interface"].startswith("public static int f_filled")
    assert "private static int f_gold" in task["java_test"]


def test_evaluation_cli_loader_dispatches_codenet_and_transcoder(tmp_path):
    _transcoder_fixture(tmp_path)
    name, tasks = load_tasks(Namespace(
        benchmark="transcoder", transcoder_path=str(tmp_path), limit=1,
    ))
    assert name == "transcoder" and len(tasks) == 1
    assert tasks[0]["source_code"] == "def addOne(x): return x+1"
