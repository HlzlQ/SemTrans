#!/usr/bin/env python
"""Use GLM to construct and validate C++17 harnesses for D2."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from semtrans.prompts import build_cpp_test_generation_prompt
from semtrans.utils.cpp_runner import cpp_tool_version, run_cpp_tests
from semtrans.utils.py2cpp_tests import (
    extract_reference_cases,
    render_cpp_test_harness,
    validate_cpp_test_spec,
)
from semtrans.utils.py2java_tests import validate_python_tests
from semtrans.utils.task_pool import convert_python_test_harness, load_d2_records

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


def _response_text(response: Any) -> str:
    return "".join(
        getattr(block, "text", "") for block in response.content
        if getattr(block, "type", "") == "text"
    ).strip()


def _parse_json_object(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(stripped[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("GLM response is not a JSON object")
    return value


def _glm_client(settings_path: Path):
    from anthropic import Anthropic

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    env = settings.get("env", {})
    base_url = env.get("ANTHROPIC_BASE_URL")
    token = env.get("ANTHROPIC_AUTH_TOKEN")
    model = env.get("ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME", "glm-5.3-flash")
    if not base_url or not token:
        raise ValueError("GLM base URL or auth token is missing from settings")
    client = Anthropic(base_url=base_url, auth_token=token, timeout=180.0, max_retries=2)
    return client, model


def _generate_valid_spec(
    client: Any,
    model: str,
    source_code: str,
    assertions: List[str],
    reference: Dict[str, Any],
    max_repairs: int,
) -> tuple:
    payload = {
        "python_source": source_code,
        "python_assertions": assertions,
        "measured_reference_tests": reference,
    }
    messages = [{
        "role": "user",
        "content": build_cpp_test_generation_prompt(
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
            validate_cpp_test_spec(spec, reference)
            harness = render_cpp_test_harness(spec)
            validation = run_cpp_tests(spec["reference_cpp"], harness)
            if not validation.success:
                raise ValueError(validation.message + "\n" + validation.compile_output + validation.stderr)
            return spec, harness, validation, attempt, ""
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)[-6000:]
            logger.warning("GLM test validation failed on attempt %d: %s", attempt, last_error[:500])
            messages.extend([
                {"role": "assistant", "content": last_output},
                {
                    "role": "user",
                    "content": (
                        "The C++ test specification failed validation. Correct the JSON while preserving "
                        "the measured reference inputs, expected values, test order, and required function "
                        "name. Return only the corrected JSON object.\nValidation error:\n" + last_error
                    ),
                },
            ])
    return None, "", None, max_repairs + 1, last_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/D2.jsonl")
    parser.add_argument("--output", default="data/D2_cpp_tests.jsonl")
    parser.add_argument("--failures", default="data/D2_cpp_test_failures.jsonl")
    parser.add_argument("--summary", default="data/D2_cpp_test_summary.json")
    parser.add_argument("--settings", default=os.path.expanduser("~/.claude/settings.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-repairs", type=int, default=3)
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
    records = load_d2_records(str(input_path), limit=None)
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
        source = str(record.get("python_code") or "")
        assertions = convert_python_test_harness(record.get("python_test_harness"))
        logger.info("GLM C++ tests %d%s: %s", processed, f"/{args.limit}" if args.limit else "", task_id)
        try:
            if not source.strip() or not assertions:
                raise ValueError("missing Python source or assertions")
            if not validate_python_tests(source, assertions):
                raise ValueError("Python reference does not pass its original assertions")
            reference = extract_reference_cases(source, assertions)
            spec, harness, validation, attempts, error = _generate_valid_spec(
                client, model, source, assertions, reference, args.max_repairs
            )
            if spec is None:
                raise ValueError(error or "GLM did not produce a valid C++ harness")
            output = {
                "id": task_id,
                "source_code": source,
                "python_tests": assertions,
                "reference_cases": reference["cases"],
                "cpp_function_name": spec["function_name"],
                "cpp_interface": spec["cpp_interface"],
                "cpp_return_type": spec["return_type"],
                "cpp_parameters": spec["parameters"],
                "cpp_tests": spec["tests"],
                "cpp_test_harness": harness,
                "validation_reference_cpp": spec["reference_cpp"],
                "test_generation_model": model,
                "test_generation_attempts": attempts,
                "reference_validation": validation.as_dict(),
            }
            _append_jsonl(output_path, output)
            completed.add(task_id)
            added += 1
        except Exception as exc:
            logger.error("C++ test construction failed for %s: %s", task_id, exc)
            _append_jsonl(failure_path, {
                "id": task_id,
                "source_code": source,
                "python_tests": assertions,
                "error": str(exc)[-8000:],
                "test_generation_model": model,
            })
            failed.add(task_id)
            new_failures += 1

    summary = {
        "input": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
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
        "compiler": cpp_tool_version(),
        "started_at": started_at,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "output": str(output_path.resolve()),
        "failures": str(failure_path.resolve()),
    }
    _write_json(summary_path, summary)
    logger.info("C++ test construction summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
