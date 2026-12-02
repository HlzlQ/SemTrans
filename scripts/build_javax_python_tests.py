#!/usr/bin/env python
"""Use GLM and real Java execution to construct validated Python tests for JavaX."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from scripts.build_d2_cpp_tests import (
    _append_jsonl,
    _glm_client,
    _parse_json_object,
    _read_jsonl,
    _response_text,
    _sharded_path,
    _write_json,
)
from semtrans.prompts import build_java_python_test_generation_prompt
from semtrans.utils.java2python_tests import (
    execute_java_oracle,
    extract_javax_source,
    javax_target_name,
    javax_task_type,
    render_python_test_harness,
    validate_java_python_test_spec,
)
from semtrans.utils.java_runner import java_tool_versions
from semtrans.utils.python_runner import run_python_tests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _generate_valid_tests(
    client: Any,
    model: str,
    source: str,
    target_name: str,
    max_repairs: int,
) -> tuple:
    payload = {"java_function_name": target_name, "java_source": source}
    messages = [{
        "role": "user",
        "content": build_java_python_test_generation_prompt(
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
        ),
    }]
    last_error = ""
    last_output = ""
    for attempt in range(1, max_repairs + 2):
        response = client.messages.create(
            model=model,
            max_tokens=8192,
            temperature=0.2,
            messages=messages,
        )
        last_output = _response_text(response)
        try:
            spec = _parse_json_object(last_output)
            validate_java_python_test_spec(spec, target_name)
            expected, java_validation = execute_java_oracle(source, spec)
            harness = render_python_test_harness(spec, expected)
            python_validation = run_python_tests(spec["reference_python"], harness)
            if not python_validation.success:
                raise ValueError(
                    "reference Python failed the Java-derived tests:\n"
                    + python_validation.stderr[-5000:]
                )
            validation = {"java": java_validation, "python": python_validation.as_dict()}
            return spec, expected, harness, validation, attempt, ""
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)[-6000:]
            logger.warning("GLM JavaX test validation failed on attempt %d: %s", attempt, last_error[:500])
            messages.extend([
                {"role": "assistant", "content": last_output},
                {
                    "role": "user",
                    "content": (
                        "The Python test specification failed validation. Correct the JSON while "
                        "preserving the target method name. Test expected values must come from Java "
                        "execution, not from guesses. Return only the corrected JSON object.\n"
                        "Validation error:\n" + last_error
                    ),
                },
            ])
    return None, [], "", None, max_repairs + 1, last_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/JavaX/javax.jsonl")
    parser.add_argument("--output", default="data/JavaX/javax_python_tests.jsonl")
    parser.add_argument("--failures", default="outputs/javax/javax_python_test_failures.jsonl")
    parser.add_argument("--summary", default="outputs/javax/javax_python_test_summary.json")
    parser.add_argument("--settings", default=os.path.expanduser("~/.claude/settings.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--task-type", choices=["all", "nl", "fwd_mnl", "bwd_mnl"], default="all")
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    input_path = Path(args.input)
    output_path = _sharded_path(Path(args.output), args.shard_index, args.num_shards)
    failure_path = _sharded_path(Path(args.failures), args.shard_index, args.num_shards)
    summary_path = _sharded_path(Path(args.summary), args.shard_index, args.num_shards)
    records = _read_jsonl(input_path)
    source_input_records = len(records)
    if args.task_type != "all":
        records = [record for record in records if javax_task_type(record) == args.task_type]
    valid_existing = _read_jsonl(output_path)
    failed_existing = _read_jsonl(failure_path)
    completed = {str(row["id"]) for row in valid_existing}
    failed = {str(row["id"]) for row in failed_existing}
    skip_ids = completed if args.retry_failures else completed | failed
    client, model = _glm_client(Path(args.settings))
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    processed = 0
    added = 0
    new_failures = 0

    for position, record in enumerate(records):
        if position % args.num_shards != args.shard_index:
            continue
        task_id = str(record.get("id", ""))
        if not task_id or task_id in skip_ids:
            continue
        if args.limit is not None and processed >= args.limit:
            break
        processed += 1
        source = ""
        task_type = ""
        logger.info("GLM JavaX Python tests %d%s: %s", processed, f"/{args.limit}" if args.limit else "", task_id)
        try:
            task_type, source = extract_javax_source(record)
            target_name = javax_target_name(source)
            spec, expected, harness, validation, attempts, error = _generate_valid_tests(
                client, model, source, target_name, args.max_repairs
            )
            if spec is None:
                raise ValueError(error or "GLM did not produce valid JavaX Python tests")
            python_tests = [
                {
                    "name": f"t{index}",
                    "arguments": test["python_arguments"],
                    "expected": expected_value,
                    "java_arguments": test["java_arguments"],
                }
                for index, (test, expected_value) in enumerate(zip(spec["tests"], expected))
            ]
            _append_jsonl(output_path, {
                "id": task_id,
                "task_type": task_type,
                "source_java": source,
                "java_function_name": spec["java_function_name"],
                "python_function_name": spec["python_function_name"],
                "python_interface": spec["python_interface"],
                "python_parameters": spec["parameters"],
                "python_tests": python_tests,
                "python_test_harness": harness,
                "validation_reference_python": spec["reference_python"],
                "test_generation_model": model,
                "test_generation_attempts": attempts,
                "reference_validation": validation,
            })
            completed.add(task_id)
            added += 1
        except Exception as exc:
            logger.error("JavaX Python test construction failed for %s: %s", task_id, exc)
            _append_jsonl(failure_path, {
                "id": task_id,
                "task_type": task_type,
                "source_java": source,
                "error": str(exc)[-8000:],
                "test_generation_model": model,
            })
            failed.add(task_id)
            new_failures += 1

    summary = {
        "input": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "source_input_records": source_input_records,
        "task_type": args.task_type,
        "input_records": len(records),
        "processed_this_run": processed,
        "added_this_run": added,
        "failures_this_run": new_failures,
        "total_valid": len(completed),
        "total_failed": len(failed),
        "model": model,
        "max_repairs": args.max_repairs,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "java_tools": java_tool_versions(),
        "python_version": sys.version.split()[0],
        "started_at": started_at,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "output": str(output_path.resolve()),
        "failures": str(failure_path.resolve()),
    }
    _write_json(summary_path, summary)
    logger.info("JavaX Python test construction summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
