#!/usr/bin/env python
"""Translate D2 to C++ with Qwen structured reasoning and retain test-passing samples."""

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
from typing import Any, Dict, List

from semtrans.prompts import build_cpp_translation_prompt, format_cpp_reasoning_target
from semtrans.stages.stage2_cpp import CppStructuredReasoning
from semtrans.stages.stage2_reasoning import is_complete_reasoning
from semtrans.utils.cpp_runner import CppTestResult, cpp_tool_version, run_cpp_tests
from semtrans.utils.seed_utils import set_global_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _sharded_path(path: Path, shard_index: int, num_shards: int) -> Path:
    if num_shards == 1:
        return path
    return path.with_name(f"{path.stem}.shard{shard_index:02d}{path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", default="data/D2_cpp_tests.jsonl")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--output", default="data/D2_cpp_verified.jsonl")
    parser.add_argument("--attempts", default="data/D2_cpp_translation_attempts.jsonl")
    parser.add_argument("--summary", default="data/D2_cpp_translation_summary.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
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
    set_global_seed(args.seed)
    translator = CppStructuredReasoning(
        args.model_path,
        device=args.device,
        temperature=args.temperature,
        max_model_len=4096,
        use_chat_template=True,
    )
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
            "Qwen C++ translation shard %d/%d, task %d%s: %s",
            args.shard_index + 1,
            args.num_shards,
            processed,
            f"/{args.limit}" if args.limit else "",
            task_id,
        )
        translator.target_interface = task["cpp_interface"]
        try:
            parsed = translator.translate(
                task["source_code"],
                max_length=args.max_new_tokens,
                return_reasoning=True,
                temperature=args.temperature,
                do_sample=args.temperature > 0,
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
        prompt = build_cpp_translation_prompt(task["source_code"], task["cpp_interface"])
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
            "model": args.model_path,
            "temperature": args.temperature,
            "seed": args.seed,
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
        "model": args.model_path,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "compiler": cpp_tool_version(),
        "started_at": started_at,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "output": str(output_path.resolve()),
        "attempts": str(attempts_path.resolve()),
    }
    _write_json(summary_path, summary)
    logger.info("C++ translation summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
