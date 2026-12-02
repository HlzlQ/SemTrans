#!/usr/bin/env python
"""Translate D2 to C++ with GLM structured reasoning and retain test-passing samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from scripts.build_d2_cpp_tests import (
    _append_jsonl,
    _glm_client,
    _read_jsonl,
    _response_text,
    _sharded_path,
    _write_json,
)
from semtrans.prompts import build_cpp_translation_prompt, format_cpp_reasoning_target
from semtrans.stages.stage2_reasoning import is_complete_reasoning, parse_structured_output
from semtrans.utils.cpp_runner import CppTestResult, cpp_tool_version, extract_cpp_code, run_cpp_tests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _request_translation(
    client: Any,
    model: str,
    prompt: str,
    temperature: float,
    max_new_tokens: int,
) -> Dict[str, str]:
    response = client.messages.create(
        model=model,
        max_tokens=max_new_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return parse_structured_output(_response_text(response), code_extractor=extract_cpp_code)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", default="data/D2_cpp_tests.jsonl")
    parser.add_argument("--settings", default=os.path.expanduser("~/.claude/settings.json"))
    parser.add_argument("--output", default="data/D2_cpp_glm_verified.jsonl")
    parser.add_argument("--attempts", default="data/D2_cpp_glm_translation_attempts.jsonl")
    parser.add_argument("--summary", default="data/D2_cpp_glm_translation_summary.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=1600)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    tests_path = Path(args.tests)
    output_path = _sharded_path(Path(args.output), args.shard_index, args.num_shards)
    attempts_path = _sharded_path(Path(args.attempts), args.shard_index, args.num_shards)
    summary_path = _sharded_path(Path(args.summary), args.shard_index, args.num_shards)
    tasks = _read_jsonl(tests_path)
    attempts_existing = _read_jsonl(attempts_path)
    verified_existing = _read_jsonl(output_path)
    completed = {str(row["id"]) for row in attempts_existing} | {
        str(row["id"]) for row in verified_existing
    }
    client, model = _glm_client(Path(args.settings))
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    processed = 0
    added = 0
    errors = Counter()

    for position, task in enumerate(tasks):
        if position % args.num_shards != args.shard_index:
            continue
        task_id = str(task["id"])
        if task_id in completed:
            continue
        if args.limit is not None and processed >= args.limit:
            break
        processed += 1
        logger.info(
            "GLM C++ translation shard %d/%d, task %d%s: %s",
            args.shard_index + 1,
            args.num_shards,
            processed,
            f"/{args.limit}" if args.limit else "",
            task_id,
        )
        prompt = build_cpp_translation_prompt(task["source_code"], task["cpp_interface"])
        try:
            parsed = _request_translation(
                client, model, prompt, args.temperature, args.max_new_tokens
            )
            if is_complete_reasoning(parsed):
                verification = run_cpp_tests(parsed["target_code"], task["cpp_test_harness"])
            else:
                verification = CppTestResult(False, "invalid_output", "incomplete three-step reasoning")
        except Exception as exc:
            logger.exception("Translation failed for %s", task_id)
            parsed = {"full_output": "", "r_exec": "", "r_plan": "", "target_code": ""}
            verification = CppTestResult(False, "runtime_error", str(exc)[-2000:])

        passed = verification.success
        errors[verification.error_type] += 1
        record = {
            "id": task_id,
            "source_code": task["source_code"],
            "target_language": "cpp",
            "cpp_interface": task["cpp_interface"],
            "cpp_test_harness": task["cpp_test_harness"],
            "r_exec": parsed.get("r_exec", ""),
            "r_plan": parsed.get("r_plan", ""),
            "target_code": parsed.get("target_code", ""),
            "full_output": parsed.get("full_output", ""),
            "origin": "direct",
            "prompt": prompt,
            "completion": format_cpp_reasoning_target(
                parsed.get("r_exec", ""), parsed.get("r_plan", ""), parsed.get("target_code", "")
            ),
            "passed": passed,
            "error_type": verification.error_type,
            "verification": verification.as_dict(),
            "model": model,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
        }
        _append_jsonl(attempts_path, record)
        if passed:
            _append_jsonl(output_path, record)
            added += 1
        completed.add(task_id)
        logger.info("Result for %s: %s", task_id, "PASS" if passed else verification.error_type)

    summary = {
        "tests": str(tests_path.resolve()),
        "tests_sha256": hashlib.sha256(tests_path.read_bytes()).hexdigest(),
        "available_tasks": len(tasks),
        "processed_this_run": processed,
        "verified_this_run": added,
        "total_verified_in_output": len(verified_existing) + added,
        "total_attempts_in_output": len(attempts_existing) + processed,
        "pass_rate_this_run": added / processed if processed else 0.0,
        "error_distribution_this_run": dict(errors),
        "model": model,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "compiler": cpp_tool_version(),
        "started_at": started_at,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "output": str(output_path.resolve()),
        "attempts": str(attempts_path.resolve()),
    }
    _write_json(summary_path, summary)
    logger.info("GLM C++ translation summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
