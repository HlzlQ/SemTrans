"""
Example: Stage I -- execution-semantics warm-up on PyX.

Runs the real Stage I pipeline: loads PyX records, converts them into the three
task formats, and fine-tunes the model.  With the flags below it runs on a few
dozen records for a handful of steps, which is enough to exercise every code
path without a long training job.

    export PYTHONPATH="$PWD"
    python examples/run_stage1.py
"""

import argparse

from semtrans import ExecutionSemanticsWarmup
from semtrans.utils.config import require_data_path
from semtrans.utils.data_utils import load_pyx_dataset, sample_pyx_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage I example")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--pyx", default="data/PyX/pyx.jsonl")
    parser.add_argument("--limit", type=int, default=48, help="PyX records to use")
    parser.add_argument("--max_steps", type=int, default=6)
    parser.add_argument("--output_dir", default="./outputs/example_stage1")
    args = parser.parse_args()

    print("=" * 70)
    print("STAGE I: EXECUTION SEMANTICS WARM-UP")
    print("=" * 70)

    warmup = ExecutionSemanticsWarmup(
        model_name=args.model,
        lambda_weight=1.0,  # weight of the forward/backward losses
    )

    records = sample_pyx_records(
        load_pyx_dataset(require_data_path(args.pyx, kind="pyx")), args.limit
    )
    print(f"Loaded {len(records)} PyX records")

    # One record -> one sample.  PyX stores exactly one of nl / fwd_mnl / bwd_mnl.
    samples = warmup.prepare_pyx_data(records)
    for task_type in ("intent", "forward", "backward"):
        example = next(s for s in samples if s["task_type"] == task_type)
        print(f"\n[{task_type}] prompt tail: {example['prompt'][-60:]!r}")
        print(f"[{task_type}] completion:  {example['completion'][:60]!r}...")

    print("\nTraining...")
    warmup.train(
        samples=samples,
        output_dir=args.output_dir,
        num_epochs=1,
        batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        max_length=1024,
        max_steps=args.max_steps,
        logging_steps=1,
    )

    print("\n" + "=" * 70)
    print(f"STAGE I COMPLETE -- checkpoint: {args.output_dir}")
    print("Next: python examples/run_stage2.py --model_path", args.output_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
