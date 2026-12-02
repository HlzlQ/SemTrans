"""
Example: the complete SemTrans pipeline (Stages I -> II -> III -> evaluation).

Every stage runs for real; the sizes are small so the script finishes quickly.
Use ``configs/default_config.yaml`` with ``scripts/train.py`` for the paper-scale
run instead.

    export PYTHONPATH="$PWD"
    python examples/complete_pipeline.py
"""

import argparse
import json

from semtrans import ExecutionSemanticsWarmup, SelfTraining, StructuredReasoning
from semtrans.utils.config import require_data_path
from semtrans.utils.data_utils import load_pyx_dataset, sample_pyx_records
from semtrans.utils.evaluation import evaluate_translation, print_evaluation_report
from semtrans.utils.task_pool import build_task_pool, load_d2_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Full SemTrans pipeline example")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--pyx", default="data/PyX/pyx.jsonl")
    parser.add_argument("--d2", default="data/D2.jsonl")
    parser.add_argument("--output_root", default="./outputs/example_pipeline")
    args = parser.parse_args()

    pyx_path = require_data_path(args.pyx, kind="pyx")
    d2_path = require_data_path(args.d2, kind="d2")

    # ---------------- Stage I ----------------
    print("=" * 70)
    print("STAGE I: EXECUTION SEMANTICS WARM-UP")
    print("=" * 70)
    warmup = ExecutionSemanticsWarmup(model_name=args.model, lambda_weight=1.0)
    records = sample_pyx_records(load_pyx_dataset(pyx_path), 48)
    samples = warmup.prepare_pyx_data(records)
    stage1_dir = f"{args.output_root}/stage1"
    warmup.train(
        samples=samples,
        output_dir=stage1_dir,
        num_epochs=1,
        batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        max_length=1024,
        max_steps=6,
        logging_steps=2,
    )
    del warmup  # free GPU memory before loading Stage II

    # ---------------- Stage II ----------------
    print("\n" + "=" * 70)
    print("STAGE II: STRUCTURED REASONING")
    print("=" * 70)
    reasoner = StructuredReasoning(model_path=stage1_dir, temperature=0.0, max_model_len=1024)
    demo = reasoner.translate("def add(a, b):\n    return a + b\n", max_length=256)
    print("R_exec:", demo["r_exec"][:200] or "<empty>")
    print("Java:", (demo["target_code"] or "<empty>")[:200])

    # ---------------- Stage III ----------------
    print("\n" + "=" * 70)
    print("STAGE III: SELF-TRAINING WITH EXECUTION FEEDBACK")
    print("=" * 70)
    stage3_dir = f"{args.output_root}/stage3"
    tasks, pool_stats = build_task_pool(load_d2_records(d2_path), limit=10)
    print("Task pool:", json.dumps(pool_stats.as_dict()))
    sampling_tasks, monitoring_tasks = tasks[:5], tasks[5:]

    trainer = SelfTraining(
        base_model_path=stage1_dir,
        structured_reasoning_module=reasoner,
        t_low=0.2,
        t_high=0.8,
        k_exploration=2,
        t_max_repair=1,
        max_new_tokens=400,
    )
    rows, training_data = trainer.run_self_training(
        unlabeled_tasks=sampling_tasks,
        mono_data=sample_pyx_records(load_pyx_dataset(pyx_path), 200),
        num_iterations=1,
        output_base_dir=stage3_dir,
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

    # ---------------- Evaluation ----------------
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)
    final_dir = f"{stage3_dir}/semtrans_iter1"
    final = StructuredReasoning(model_path=final_dir, temperature=0.0, max_model_len=1024)
    predictions = [
        final.translate(task["source_code"], max_length=400)["target_code"]
        for task in monitoring_tasks
    ]
    metrics = evaluate_translation(predictions, monitoring_tasks)
    print_evaluation_report(metrics)

    print("Monitoring history:")
    for row in rows:
        print(f"  {row['tag']:<8} {row['passed']}/{row['total']} = {row['ca@1'] * 100:.1f}%")
    print(f"Training samples collected: {len(training_data)}")


if __name__ == "__main__":
    main()
