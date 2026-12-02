#!/usr/bin/env python3
"""
Translate a Python program to Java with SemTrans structured reasoning.

Examples
--------
::

    export PYTHONPATH="$PWD"
    python scripts/translate.py --model_path outputs/smoke/stage1 \
        --source_file examples/samples/sample_add.py --show_reasoning

    python scripts/translate.py --model_path outputs/smoke/stage1 \
        --source_code "def add(a, b): return a + b"

Pass ``--verify`` with ``--test_data`` to compile the generated Java and run the
task's unit tests immediately.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from semtrans.stages import StructuredReasoning
from semtrans.utils.evaluation import verify_java_prediction
from semtrans.utils.task_pool import build_task_pool, load_d2_records


def main(argv: Optional[List[str]] = None) -> int:
    """
    Run the translation CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Translate Python to Java with SemTrans")
    parser.add_argument("--model_path", required=True, help="Checkpoint to load")
    parser.add_argument("--source_file", help="Path to a Python source file")
    parser.add_argument("--source_code", help="Python source code as a string")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0 = greedy, the evaluation setting)")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Generation budget; defaults to stage2.max_new_tokens from --config, "
        "else 2048. Small models write long R_plan sections and truncate early.",
    )
    parser.add_argument("--device", default=None, help="cuda / cuda:0 / cpu")
    parser.add_argument("--num_tokens", type=int, default=None,
                        help=argparse.SUPPRESS)  # legacy alias, unused
    parser.add_argument("--show_reasoning", action="store_true",
                        help="Print R_exec and R_plan alongside the code")
    parser.add_argument("--dump_json", default=None,
                        help="Write the full result (including reasoning) to this JSON file")
    parser.add_argument("--verify", action="store_true",
                        help="Compile and test the generated Java against a D2 task")
    parser.add_argument("--test_data", default=None,
                        help="D2 JSONL used to look up the unit tests for --verify")
    parser.add_argument("--task_id", default=None,
                        help="D2 record id to verify against (defaults to the first usable task)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed (matters when temperature > 0)")
    parser.add_argument("--config", default=None,
                        help="Optional config file supplying stage2.max_new_tokens")
    args = parser.parse_args(argv)

    from semtrans.utils.seed_utils import set_global_seed

    set_global_seed(args.seed)

    if args.max_new_tokens is None:
        budget = 2048
        if args.config:
            from semtrans.utils.config import get, load_config

            budget = int(get(load_config(args.config), "stage2.max_new_tokens", budget))
        args.max_new_tokens = budget

    if args.source_file:
        with open(args.source_file, "r", encoding="utf-8") as handle:
            source_code = handle.read()
    elif args.source_code:
        source_code = args.source_code
    else:
        parser.error("provide either --source_file or --source_code")

    print(f"Loading model from {args.model_path} ...")
    reasoning = StructuredReasoning(
        model_path=args.model_path,
        device=args.device,
        temperature=args.temperature,
    )

    result = reasoning.translate(source_code, max_length=args.max_new_tokens)

    print("\n" + "=" * 70)
    print("TRANSLATION RESULT")
    print("=" * 70)
    if args.show_reasoning:
        print("\n[Step 1] Execution Semantics Understanding (R_exec)")
        print("-" * 70)
        print(result.get("r_exec") or "<not produced>")
        print("\n[Step 2] Translation Planning (R_plan)")
        print("-" * 70)
        print(result.get("r_plan") or "<not produced>")
        print("\n[Step 3] Java Code")
        print("-" * 70)
    target_code = result.get("target_code") or ""
    if target_code:
        print(target_code)
    else:
        # Not a crash, but the run did not answer the question: say so plainly.
        print("<no Java code was produced>")
        print(
            "\nThe generation budget was exhausted before the ```java block. "
            "Re-run with a larger --max_new_tokens (e.g. 2048).",
            file=sys.stderr,
        )
    print("=" * 70)

    if args.dump_json:
        import json

        with open(args.dump_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
        print(f"Full result written to {args.dump_json}")

    exit_code = 0
    if args.verify:
        if not args.test_data:
            parser.error("--verify requires --test_data")
        records = load_d2_records(args.test_data)
        tasks, _ = build_task_pool(records, limit=None)
        task = next(
            (item for item in tasks if args.task_id and item["id"] == args.task_id),
            tasks[0] if tasks else None,
        )
        if task is None:
            print("No usable task found for verification")
            return 1
        verdict = verify_java_prediction(result.get("target_code", ""), task)
        print(f"\nVerification against {task['id']}: {verdict.error_type}")
        if not verdict.success:
            print(verdict.short_message())
            exit_code = 2
        else:
            print("All unit tests passed.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
