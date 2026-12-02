"""
Example: Stage II -- structured reasoning translation.

Translates Python to Java with the three-step interface (R_exec -> R_plan ->
code) and optionally verifies the result with real ``javac``/``java``.

    export PYTHONPATH="$PWD"
    python examples/run_stage2.py --model_path outputs/example_stage1
"""

import argparse

from semtrans import StructuredReasoning
from semtrans.utils.config import require_data_path
from semtrans.utils.evaluation import verify_java_prediction
from semtrans.utils.task_pool import build_task_pool, load_d2_records

PYTHON_CODE = '''
def process_list(items):
    result = []
    for item in items:
        if isinstance(item, int):
            result.append(item * 2)
        else:
            result.append(item.upper())
    return result
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage II example")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--d2", default="data/D2.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    reasoning = StructuredReasoning(model_path=args.model_path, temperature=0.0)

    print("=" * 70)
    print("STAGE II: STRUCTURED REASONING")
    print("=" * 70)

    result = reasoning.translate(PYTHON_CODE, max_length=args.max_new_tokens)
    print("\nStep 1 -- R_exec:\n" + (result["r_exec"] or "<empty>"))
    print("\nStep 2 -- R_plan:\n" + (result["r_plan"] or "<empty>"))
    print("\nStep 3 -- Java:\n" + (result["target_code"] or "<empty>"))

    # Batch translation uses the same code path with several prompts per call.
    batch = reasoning.batch_translate(
        ["def add(a, b): return a + b", "def reverse(s): return s[::-1]"],
        batch_size=2,
        max_length=args.max_new_tokens,
    )
    print(f"\nBatch translation produced {len(batch)} results")

    if args.verify:
        tasks, _ = build_task_pool(load_d2_records(require_data_path(args.d2, kind="d2")), limit=1)
        task = tasks[0]
        generated = reasoning.translate(task["source_code"], max_length=args.max_new_tokens)
        verdict = verify_java_prediction(generated["target_code"], task)
        print(f"\nVerification of {task['id']}: {verdict.error_type}")
        print(verdict.short_message())


if __name__ == "__main__":
    main()
