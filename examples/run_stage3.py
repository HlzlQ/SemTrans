"""
Example: Stage III -- self-training with execution feedback.

Runs one full iteration on a handful of D2 tasks: hierarchical sampling with real
``javac``/``java`` verification, rationale reconstruction for hard samples,
experience replay, and retraining from M0.

    export PYTHONPATH="$PWD"
    python examples/run_stage3.py --model_path outputs/example_stage1
"""

import argparse

from semtrans import SelfTraining, StructuredReasoning
from semtrans.utils.config import require_data_path
from semtrans.utils.data_utils import load_pyx_dataset, sample_pyx_records
from semtrans.utils.task_pool import build_task_pool, load_d2_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage III example")
    parser.add_argument("--model_path", required=True, help="Base model M0 (Stage I output)")
    parser.add_argument("--d2", default="data/D2.jsonl")
    parser.add_argument("--pyx", default="data/PyX/pyx.jsonl")
    parser.add_argument("--num_tasks", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--k_exploration", type=int, default=2)
    parser.add_argument("--t_max_repair", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=400)
    parser.add_argument("--output_dir", default="./outputs/example_stage3")
    args = parser.parse_args()

    print("=" * 70)
    print("STAGE III: SELF-TRAINING WITH EXECUTION FEEDBACK")
    print("=" * 70)

    reasoner = StructuredReasoning(
        model_path=args.model_path, temperature=0.2, max_model_len=1024
    )
    trainer = SelfTraining(
        base_model_path=args.model_path,
        structured_reasoning_module=reasoner,
        t_low=0.2,
        t_high=0.8,
        k_exploration=args.k_exploration,
        t_max_repair=args.t_max_repair,
        max_new_tokens=args.max_new_tokens,
    )

    # Sampling pool and monitoring pool must be disjoint.
    records = load_d2_records(require_data_path(args.d2, kind="d2"))
    tasks, stats = build_task_pool(records, limit=args.num_tasks * 2)
    print(f"Task pool: {stats.as_dict()}")
    sampling_tasks = tasks[: args.num_tasks]
    monitoring_tasks = tasks[args.num_tasks:]

    mono_data = sample_pyx_records(
        load_pyx_dataset(require_data_path(args.pyx, kind="pyx")), 200
    )

    rows, training_data = trainer.run_self_training(
        unlabeled_tasks=sampling_tasks,
        mono_data=mono_data,
        num_iterations=args.iterations,
        output_base_dir=args.output_dir,
        replay_ratio=0.1,
        heldout_tasks=monitoring_tasks,
        train_kwargs={
            "num_epochs": 1,
            "batch_size": 1,
            "gradient_accumulation_steps": 4,
            "learning_rate": 1e-5,
            "max_length": 1024,
            "max_steps": 4,
            "logging_steps": 1,
        },
    )

    print("\nMonitoring results (greedy CA@1 on tasks disjoint from sampling):")
    for row in rows:
        print(f"  {row['tag']:<8} {row['passed']}/{row['total']} = {row['ca@1'] * 100:.1f}%")
    print(f"\nCollected {len(training_data)} training samples")
    print(f"Checkpoint: {args.output_dir}")


if __name__ == "__main__":
    main()
