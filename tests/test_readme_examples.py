"""
Execute the API usage documented in README.md and examples/.

The original README called a non-existent ``format_for_training`` helper and a
``warmup.train`` signature that did not match the implementation, so the first
thing a reader tried crashed.  These tests bind every documented call to the real
API by introspecting signatures and, where cheap, by invoking the call.
"""

from __future__ import annotations

import ast
import inspect
import os
import re

import pytest

from semtrans import ExecutionSemanticsWarmup, SelfTraining, StructuredReasoning
from semtrans.utils.data_utils import load_pyx_dataset, sample_pyx_records

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(REPO_ROOT, "README.md")
EXAMPLES = os.path.join(REPO_ROOT, "examples")


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _python_blocks(text: str) -> list:
    """Return the bodies of fenced ```python blocks."""
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_readme_python_blocks_are_syntactically_valid():
    blocks = _python_blocks(_read(README))
    assert blocks, "README should contain python examples"
    for index, block in enumerate(blocks):
        try:
            ast.parse(block)
        except SyntaxError as exc:  # pragma: no cover - failure path
            pytest.fail(f"README python block {index} does not parse: {exc}")


def test_readme_does_not_reference_removed_helpers():
    text = _read(README)
    # ``format_for_training`` never existed in the implementation.
    assert "format_for_training" not in text


def test_documented_signatures_match_the_implementation():
    """Every keyword mentioned in README calls must be a real parameter."""
    expectations = {
        "warmup.train": (ExecutionSemanticsWarmup.train, {"samples", "output_dir", "num_epochs",
                                                          "batch_size", "gradient_accumulation_steps",
                                                          "learning_rate", "max_length"}),
        "run_self_training": (SelfTraining.run_self_training, {"unlabeled_tasks", "mono_data",
                                                               "num_iterations", "output_base_dir",
                                                               "heldout_tasks"}),
        "translate": (StructuredReasoning.translate, {"source_code", "max_length"}),
        "prepare_pyx_data": (ExecutionSemanticsWarmup.prepare_pyx_data, {"pyx_samples"}),
    }
    for name, (function, expected) in expectations.items():
        parameters = set(inspect.signature(function).parameters)
        missing = expected - parameters
        assert not missing, f"{name} is documented with unknown parameters: {sorted(missing)}"


def test_readme_library_snippet_constructs_without_downloading_models():
    """The Stage I object can be built without loading weights (cheap check)."""
    warmup = ExecutionSemanticsWarmup(model_name="Qwen/Qwen2.5-Coder-0.5B-Instruct",
                                      lambda_weight=1.0, load_model_now=False)
    assert warmup.lambda_weight == 1.0
    assert warmup.tokenizer is not None


def test_sample_pyx_records_is_balanced_for_the_documented_48():
    path = os.path.abspath(os.path.join(REPO_ROOT, "data", "PyX", "pyx.jsonl"))
    if not os.path.exists(path):
        pytest.skip("PyX corpus not available")
    records = sample_pyx_records(load_pyx_dataset(path), 48)
    from semtrans.utils.data_utils import build_stage1_samples, summarize_samples

    counts = summarize_samples(build_stage1_samples(records))
    assert counts["total"] == 48
    for task in ("intent", "forward", "backward"):
        assert counts[task] == 16, counts


@pytest.mark.parametrize("script", ["run_stage1.py", "run_stage2.py", "run_stage3.py",
                                    "complete_pipeline.py"])
def test_example_scripts_parse_and_expose_main(script):
    path = os.path.join(EXAMPLES, script)
    assert os.path.exists(path), f"{script} is missing"
    tree = ast.parse(_read(path))
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "main" in functions, f"{script} should define main()"

    # Every semtrans symbol imported by the example must exist.
    import semtrans
    import semtrans.utils.data_utils as data_utils
    import semtrans.utils.evaluation as evaluation
    import semtrans.utils.task_pool as task_pool

    modules = {
        "semtrans": semtrans,
        "semtrans.utils.data_utils": data_utils,
        "semtrans.utils.evaluation": evaluation,
        "semtrans.utils.task_pool": task_pool,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            module = modules[node.module]
            for alias in node.names:
                assert hasattr(module, alias.name), (
                    f"{script} imports missing symbol {alias.name} from {node.module}"
                )


def test_example_data_files_exist():
    for filename in ("sample_add.py", "sample_filter.py"):
        path = os.path.join(EXAMPLES, "samples", filename)
        assert os.path.exists(path), f"missing example data file {filename}"
        ast.parse(_read(path))  # must be valid Python
