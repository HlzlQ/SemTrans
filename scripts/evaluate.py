#!/usr/bin/env python3
"""
Evaluate a SemTrans checkpoint and report real CA@1 / pass@1.

Supported benchmarks and data sources:

``--benchmark humaneval_x``
    HumanEval-X Python->Java by default, Python->C++ with ``--target_language cpp``,
    or Java->Python direct translation with ``--target_language python``.
    Verification runs the target language's own driver.
``--benchmark d2``
    The D2 task pool; verification runs the translated unit-test harness.
``--benchmark transcoder``
    Cleaned Python functions with 482 Java or 466 usable C++ differential harnesses.
``--benchmark codenet``
    Complete Python programs translated to Java Main or a C++17 main program,
    checked on their supplied stdin/stdout pairs (200 tasks).
``--test_data <file.jsonl>``
    Any JSONL of tasks with ``source_code`` and test cases.

``--method semtrans|direct|cot``
    The method under evaluation: structured reasoning (default), direct
    generation, or zero-shot chain-of-thought.  All methods run under an
    identical protocol (same harness, decoding and post-processing), which is
    what makes the baseline comparison fair.

Examples
--------
::

    export PYTHONPATH="$PWD"

    python scripts/evaluate.py --model_path outputs/smoke/stage1 \
        --benchmark humaneval_x \
        --humaneval_x_path evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl \
        --humaneval_x_python_path evaluation_dataset/ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl \
        --limit 20 --output_dir outputs/eval

    python scripts/evaluate.py --model_path outputs/smoke/stage3/semtrans_iter1 \
        --benchmark d2 --d2_path data/D2.jsonl --limit 20 --output_dir outputs/eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional

from semtrans.prompts import build_cpp_repair_prompt
from semtrans.stages import StructuredReasoning
from semtrans.stages.stage2_cpp import CppStructuredReasoning
from semtrans.utils.config import load_config, resolve_data_path
from semtrans.utils.evaluation import (
    print_evaluation_report,
    verify_cpp_prediction,
    verify_java_prediction,
    verify_python_prediction,
)
from semtrans.utils.cpp_benchmarks import (
    load_codenet_cpp,
    load_humaneval_x_python_to_cpp,
    load_transcoder_cpp,
)
from semtrans.utils.python_benchmarks import (
    load_codenet_java_to_python,
    load_humaneval_x_java_to_python,
    load_transcoder_java_to_python,
)
from semtrans.utils.cpp_runner import cpp_tool_version
from semtrans.utils.humaneval_x import load_humaneval_x_python_to_java, verify_humaneval_x
from semtrans.utils.java_runner import java_tool_versions
from semtrans.utils.task_pool import build_task_pool, load_d2_records
from semtrans.utils.benchmarks import load_codenet, load_transcoder


def summarize_verdicts(results: List[Dict], verdicts: List) -> Dict:
    """
    Aggregate already-computed verification verdicts into metrics.

    Args:
        results: Per-task result records (``id``, ``passed``, ``error_type``).
        verdicts: The corresponding Java or C++ verification results.

    Returns:
        Metrics dictionary with ``ca@1``, ``pass@1``, counts, the error-type
        distribution and the per-task records.
    """
    from semtrans.utils.java_runner import ERROR_TYPES

    distribution = {name: 0 for name in ERROR_TYPES}
    for verdict in verdicts:
        distribution[verdict.error_type] = distribution.get(verdict.error_type, 0) + 1

    passed = sum(1 for result in results if result["passed"])
    total = len(results)
    accuracy = passed / total if total else 0.0
    return {
        "ca@1": accuracy,
        "pass@1": accuracy,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "error_distribution": distribution,
        "per_task": [
            {
                "index": index,
                "id": row["id"],
                "passed": row["passed"],
                "error_type": row["error_type"],
                "message": row["message"],
            }
            for index, row in enumerate(results)
        ],
    }


def resolve_benchmark(args) -> str:
    """
    Infer the benchmark from the supplied flags when it was not given.

    Args:
        args: Parsed CLI arguments.

    Returns:
        One of ``humaneval_x``, ``d2`` or ``custom``.

    Raises:
        ValueError: If nothing at all was supplied.
    """
    if args.benchmark:
        return args.benchmark
    if args.test_data:
        return "custom"
    # Prefer HumanEval-X (the documented default benchmark) when both are present.
    if resolve_data_path(args.humaneval_x_path, kind="humaneval_x"):
        return "humaneval_x"
    if args.d2_path and resolve_data_path(args.d2_path, kind="d2"):
        return "d2"
    raise ValueError(
        "no evaluation data found: pass --test_data, --d2_path or --humaneval_x_path"
    )


def load_tasks(args) -> tuple:
    """
    Load the evaluation tasks for the selected benchmark.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Tuple ``(name, tasks)`` where each task is a dict with ``id``,
        ``source_code`` and verification information.

    Raises:
        ValueError: If no data source was supplied.
    """
    args.benchmark = resolve_benchmark(args)
    target_language = getattr(args, "target_language", "java")
    if target_language in ("cpp", "python") and args.benchmark not in ("humaneval_x", "transcoder", "codenet"):
        raise ValueError(
            f"--target_language {target_language} supports humaneval_x, transcoder, and codenet"
        )
    if args.benchmark == "humaneval_x":
        python_path = resolve_data_path(args.humaneval_x_python_path, kind="humaneval_x_python")
        if target_language == "python":
            java_path = resolve_data_path(args.humaneval_x_path, kind="humaneval_x")
            if not java_path or not python_path:
                raise FileNotFoundError(
                    "Both HumanEval-X Java and Python splits are required for Java-to-Python evaluation"
                )
            return "humaneval_x", load_humaneval_x_java_to_python(
                java_path, python_path, limit=args.limit
            )
        if target_language == "cpp":
            cpp_path = resolve_data_path(args.humaneval_x_cpp_path, kind="humaneval_x_cpp")
            if not cpp_path or not python_path:
                raise FileNotFoundError(
                    "Both HumanEval-X C++ and Python splits are required; pass "
                    "--humaneval_x_cpp_path and --humaneval_x_python_path, or set "
                    "SEMTRANS_HUMANEVAL_X_CPP_PATH and SEMTRANS_HUMANEVAL_X_PYTHON_PATH"
                )
            return "humaneval_x", load_humaneval_x_python_to_cpp(
                cpp_path, python_path, limit=args.limit
            )

        java_path = resolve_data_path(args.humaneval_x_path, kind="humaneval_x")
        if not java_path or not python_path:
            raise FileNotFoundError(
                "Both HumanEval-X language splits are required; pass "
                "--humaneval_x_path and --humaneval_x_python_path, or set "
                "SEMTRANS_HUMANEVAL_X_PATH and SEMTRANS_HUMANEVAL_X_PYTHON_PATH"
            )
        tasks = []
        for item in load_humaneval_x_python_to_java(java_path, python_path, limit=args.limit):
            tasks.append(
                {
                    "id": item.task_id,
                    "source_code": item.python_source,
                    "java_test": item.java_test,
                    "humaneval": item,
                    "target_interface": item.declaration,
                }
            )
        return "humaneval_x", tasks

    if args.benchmark in ("transcoder", "codenet"):
        root = resolve_data_path(getattr(args, f"{args.benchmark}_path"), kind=args.benchmark)
        if not root:
            raise FileNotFoundError(f"{args.benchmark} directory not found")
        if target_language == "python":
            loader = load_transcoder_java_to_python if args.benchmark == "transcoder" else load_codenet_java_to_python
        elif target_language == "cpp":
            loader = load_transcoder_cpp if args.benchmark == "transcoder" else load_codenet_cpp
        else:
            loader = load_transcoder if args.benchmark == "transcoder" else load_codenet
        return args.benchmark, loader(root, limit=args.limit)

    if args.benchmark == "d2":
        path = resolve_data_path(args.d2_path, kind="d2")
        if not path:
            raise FileNotFoundError("D2 dataset not found; pass --d2_path or set SEMTRANS_D2_PATH")
        records = load_d2_records(path, limit=None if args.limit is None else args.limit * 3)
        tasks, _ = build_task_pool(records, limit=args.limit)
        return "d2", tasks

    if args.test_data:
        records = load_d2_records(args.test_data, limit=args.limit)
        tasks, _ = build_task_pool(records, limit=args.limit)
        return "custom", tasks

    raise ValueError("provide --benchmark humaneval_x|d2 or --test_data")


def _build_translator(args):
    """
    Instantiate the translation method under evaluation.

    All methods share the same model checkpoint, decoding settings and
    post-processing; they differ *only* in the prompt/structure, which is what
    makes the baseline comparison protocol-fair (reviewer concern #10).
    """
    if args.target_language == "python" and args.method != "direct":
        raise ValueError("Java-to-Python evaluation currently supports --method direct")
    if args.method == "reflexion" and args.target_language != "cpp":
        raise ValueError("Reflexion evaluation currently requires --target_language cpp")
    if args.inference_backend == "vllm":
        if args.method != "direct" or args.target_language != "cpp":
            raise ValueError("vLLM evaluation currently supports --method direct --target_language cpp")
        from semtrans.utils.baselines import VllmDirectTranslator

        return VllmDirectTranslator(args.model_path)
    if args.api_backend == "glm":
        if args.method != "direct" or args.target_language != "cpp":
            raise ValueError("GLM API evaluation currently supports --method direct --target_language cpp")
        from semtrans.utils.baselines import GlmDirectTranslator

        return GlmDirectTranslator(
            args.model_path, temperature=args.temperature, settings_path=args.api_settings
        )
    if args.method == "semtrans":
        cls = CppStructuredReasoning if args.target_language == "cpp" else StructuredReasoning
        return cls(model_path=args.model_path, device=args.device, temperature=args.temperature)
    from semtrans.utils.baselines import CoTTranslator, DirectTranslator, ReflexionTranslator

    if args.method == "reflexion":
        cls = ReflexionTranslator
    else:
        cls = DirectTranslator if args.method == "direct" else CoTTranslator
    return cls(
        args.model_path,
        device=args.device,
        temperature=args.temperature,
        target_language=args.target_language,
        load_in_4bit=args.load_in_4bit,
    )


def _count_tokens(tokenizer, text: str) -> int:
    """Token count of ``text`` under ``tokenizer`` (0 for empty text)."""
    if not text:
        return 0
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main(argv: Optional[List[str]] = None) -> int:
    """
    Run the evaluation CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Evaluate SemTrans with real execution")
    parser.add_argument("--model_path", required=True, help="Checkpoint to evaluate")
    parser.add_argument(
        "--method",
        choices=["semtrans", "direct", "cot", "reflexion"],
        default="semtrans",
        help="Translation method: structured reasoning (default), direct "
        "generation, or zero-shot chain-of-thought. All methods share the "
        "harness, decoding and post-processing.",
    )
    parser.add_argument("--inference_backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--api_backend", choices=["none", "glm"], default="none")
    parser.add_argument("--api_settings", default=os.path.expanduser("~/.claude/settings.json"))
    parser.add_argument(
        "--benchmark",
        choices=["humaneval_x", "transcoder", "codenet", "d2"],
        default=None,
        help="Benchmark to run. Inferred when omitted: --test_data implies a "
        "custom D2-format file, --d2_path implies 'd2', otherwise HumanEval-X.",
    )
    parser.add_argument(
        "--target_language",
        choices=["java", "cpp", "python"],
        default="java",
        help="Target language for HumanEval-X, TransCoder, and CodeNet; python means Java-to-Python direct translation",
    )
    parser.add_argument("--test_data", default=None, help="Custom D2-format JSONL")
    parser.add_argument("--d2_path", default="data/D2.jsonl")
    parser.add_argument("--transcoder_path", default="evaluation_dataset/TransCoder_cleaned")
    parser.add_argument("--codenet_path", default="evaluation_dataset/codenet")
    parser.add_argument(
        "--humaneval_x_path",
        default="evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl",
    )
    parser.add_argument(
        "--humaneval_x_cpp_path",
        default="evaluation_dataset/ZhipuAI/humaneval-x/data/cpp/data/humaneval.jsonl",
    )
    parser.add_argument(
        "--humaneval_x_python_path",
        default="evaluation_dataset/ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N tasks")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = greedy decoding (the paper's evaluation setting)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed (matters when temperature > 0)")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Programs per generation call")
    parser.add_argument("--device", default=None)
    parser.add_argument("--load_in_4bit", action="store_true", help="Use NF4 weights with BF16 compute")
    parser.add_argument("--compile_timeout", type=float, default=60)
    parser.add_argument("--run_timeout", type=float, default=20)
    parser.add_argument("--config", default=None,
                        help="Optional config file used to fill in default data paths")
    args = parser.parse_args(argv)

    from semtrans.utils.seed_utils import set_global_seed

    set_global_seed(args.seed)

    if args.config:
        config = load_config(args.config)
        args.d2_path = config.get("data", {}).get("d2_dataset") or args.d2_path
        args.humaneval_x_path = config.get("data", {}).get(
            "humaneval_x_java"
        ) or args.humaneval_x_path
        args.humaneval_x_cpp_path = config.get("data", {}).get(
            "humaneval_x_cpp"
        ) or args.humaneval_x_cpp_path
        args.humaneval_x_python_path = config.get("data", {}).get(
            "humaneval_x_python"
        ) or args.humaneval_x_python_path
        for key in ("transcoder", "codenet"):
            configured = config.get("data", {}).get(key)
            if configured:
                setattr(args, f"{key}_path", configured)
        if args.limit is None:
            args.limit = config.get("evaluation", {}).get("smoke_num_tasks")
        args.compile_timeout = float(config.get("evaluation", {}).get("compile_timeout", args.compile_timeout))
        args.run_timeout = float(config.get("evaluation", {}).get("run_timeout", args.run_timeout))

    print("=" * 70)
    print("SEMTRANS EVALUATION")
    print("=" * 70)
    print(f"Model:      {args.model_path}")
    print(f"Method:     {args.method}")
    if args.benchmark is None:
        args.benchmark = resolve_benchmark(args)
    print(f"Benchmark:  {args.benchmark}")
    print(f"Target:     {args.target_language}")

    name, tasks = load_tasks(args)
    if not tasks:
        print("No evaluable tasks found")
        return 1
    print(f"Tasks:      {len(tasks)}")
    print("=" * 70 + "\n")

    translator = _build_translator(args)

    import time
    from datetime import datetime, timezone

    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()

    predictions: List[str] = []
    results: List[Dict] = []
    verdicts = []
    for index, task in enumerate(tasks):
        translator.interface_mode = task.get("interface_mode", "function")
        translator.target_interface = task.get("target_interface", "")
        gen_start = time.perf_counter()
        generated = translator.batch_translate(
            [task["source_code"]], batch_size=args.batch_size, max_length=args.max_new_tokens
        )
        gen_seconds = time.perf_counter() - gen_start
        prediction = generated[0].get("target_code", "")
        predictions.append(prediction)

        # Reflexion may perform one repair using this real execution verdict.
        verify_start = time.perf_counter()
        if args.target_language == "cpp":
            verdict = verify_cpp_prediction(
                prediction, task, compile_timeout=args.compile_timeout, run_timeout=args.run_timeout
            )
        elif args.target_language == "python":
            verdict = verify_python_prediction(
                prediction, task, compile_timeout=args.compile_timeout, run_timeout=args.run_timeout
            )
        elif "humaneval" in task:
            verdict = verify_humaneval_x(
                task["humaneval"], prediction, args.compile_timeout, args.run_timeout
            )
        else:
            verdict = verify_java_prediction(
                prediction, task, compile_timeout=args.compile_timeout, run_timeout=args.run_timeout
            )
        initial_prediction = ""
        repair_prediction = ""
        initial_error_type = ""
        generation_attempts = 1
        repair_prompt_tokens = 0
        repair_completion_tokens = 0
        if args.method == "reflexion" and not verdict.success:
            initial_prediction = prediction
            initial_error_type = verdict.error_type
            repair_prompt = build_cpp_repair_prompt(
                task["source_code"],
                prediction,
                verdict.short_message(2000),
                interface_mode=task.get("interface_mode", "function"),
                target_interface=task.get("target_interface", ""),
            )
            repair_start = time.perf_counter()
            repaired = translator.repair(
                task["source_code"],
                prediction,
                verdict.short_message(2000),
                max_new_tokens=args.max_new_tokens,
            )
            gen_seconds += time.perf_counter() - repair_start
            generation_attempts = 2
            prediction = repaired.get("target_code", "")
            predictions[-1] = prediction
            repair_prediction = prediction
            repair_prompt_tokens = _count_tokens(translator.tokenizer, repair_prompt)
            repair_completion_tokens = _count_tokens(
                translator.tokenizer, repaired.get("full_output", "") or prediction
            )
            if args.target_language == "cpp":
                verdict = verify_cpp_prediction(
                    prediction, task, compile_timeout=args.compile_timeout, run_timeout=args.run_timeout
                )
            else:
                verdict = verify_java_prediction(
                    prediction, task, compile_timeout=args.compile_timeout, run_timeout=args.run_timeout
                )
        verify_seconds = time.perf_counter() - verify_start
        verdicts.append(verdict)

        render = getattr(translator, "render_prompt", None) or getattr(
            translator, "_render"
        )
        prompt_tokens = generated[0].get("prompt_tokens")
        completion_tokens = generated[0].get("completion_tokens")
        if prompt_tokens is None:
            prompt_tokens = _count_tokens(translator.tokenizer, render(task["source_code"]))
        if completion_tokens is None:
            completion_tokens = _count_tokens(
                translator.tokenizer, generated[0].get("full_output", "") or prediction
            )
        prompt_tokens += repair_prompt_tokens
        completion_tokens += repair_completion_tokens
        results.append(
            {
                "id": task.get("id", ""),
                "source_code": task["source_code"],
                "prediction": prediction,
                "initial_prediction": initial_prediction,
                "repair_prediction": repair_prediction,
                "initial_error_type": initial_error_type,
                "generation_attempts": generation_attempts,
                "feedback_rounds": generation_attempts - 1,
                "r_exec": generated[0].get("r_exec", ""),
                "r_plan": generated[0].get("r_plan", ""),
                "passed": verdict.success,
                "error_type": verdict.error_type,
                "message": verdict.short_message(800),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "generation_seconds": round(gen_seconds, 4),
                "verification_seconds": round(verify_seconds, 4),
                "test_count": task.get("test_count"),
                "target_language": args.target_language,
                "interface_mode": task.get("interface_mode", "function"),
            }
        )
        status = "PASS" if verdict.success else verdict.error_type.upper()
        print(f"[{index + 1}/{len(tasks)}] {task.get('id', '')}: {status}")

    wall_seconds = time.perf_counter() - wall_start
    metrics = summarize_verdicts(results, verdicts)

    print_evaluation_report(metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    language_suffix = {"cpp": "_cpp", "python": "_python", "java": ""}[args.target_language]
    stem = f"{name}{language_suffix}_{args.method}_{os.path.basename(os.path.normpath(args.model_path))}_seed{args.seed}"
    results_path = os.path.join(args.output_dir, f"{stem}_results.jsonl")
    with open(results_path, "w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    generation_seconds = sum(row["generation_seconds"] for row in results)
    verification_seconds = sum(row["verification_seconds"] for row in results)
    prompt_tokens = [row["prompt_tokens"] for row in results]
    completion_tokens = [row["completion_tokens"] for row in results]

    metrics_path = os.path.join(args.output_dir, f"{stem}_metrics.json")
    summary = {key: value for key, value in metrics.items() if key != "per_task"}
    summary.update(
        {
            "benchmark": name,
            "target_language": args.target_language,
            "method": args.method,
            "max_feedback_rounds": 1 if args.method == "reflexion" else 0,
            "total_generation_attempts": sum(row["generation_attempts"] for row in results),
            "api_backend": args.api_backend,
            "inference_backend": args.inference_backend,
            "load_in_4bit": args.load_in_4bit,
            "chat_template_kwargs": getattr(translator, "chat_template_kwargs", {}),
            "empty_thinking_prefill": any(
                name in args.model_path.lower() for name in ("kimi-dev", "glm-4.7-flash")
            ),
            "model": args.model_path,
            "temperature": args.temperature,
            "seed": args.seed,
            "verification": {"compile_timeout": args.compile_timeout, "run_timeout": args.run_timeout},
            "task_ids": [str(task.get("id", "")) for task in tasks],
            "task_set_sha256": hashlib.sha256(
                "\n".join(sorted(str(task.get("id", "")) for task in tasks)).encode("utf-8")
            ).hexdigest(),
            "task_content_sha256": hashlib.sha256(json.dumps(
                [{key: task.get(key) for key in (
                    "id", "source_code", "java_test", "cpp_prefix", "cpp_test", "python_test",
                    "stdio_tests", "target_interface"
                )} for task in tasks], sort_keys=True, ensure_ascii=False
            ).encode("utf-8")).hexdigest(),
            "decoding": {
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "num_generations_per_task": 2 if args.method == "reflexion" else 1,
            },
            "timing": {
                "started_at": started_at,
                "wall_seconds": round(wall_seconds, 3),
                "generation_seconds": round(generation_seconds, 3),
                "verification_seconds": round(verification_seconds, 3),
                "verification_share": round(
                    verification_seconds / wall_seconds, 4
                )
                if wall_seconds
                else 0.0,
            },
            "sequence_length": {
                "avg_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
                "avg_completion_tokens": sum(completion_tokens) / len(completion_tokens),
                "max_completion_tokens": max(completion_tokens),
                "total_tokens": sum(prompt_tokens) + sum(completion_tokens),
            },
            "java_tools": java_tool_versions() if args.target_language == "java" else {},
            "cpp_tool": cpp_tool_version() if args.target_language == "cpp" else "",
            "python_tool": sys.version.split()[0] if args.target_language == "python" else "",
        }
    )
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Per-task results: {results_path}")
    print(f"Metrics:          {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
