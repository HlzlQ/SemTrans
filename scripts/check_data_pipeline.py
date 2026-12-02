#!/usr/bin/env python3
"""
Self-check for the data layer: PyX adaptation, decontamination, tokenization.

This is the runnable evidence for the pure-function requirements: it reads real
PyX records, builds the three Stage I task types, runs the three-stage
decontamination pipeline over real D2 records, and prints the resulting counts.

Usage::

    export PYTHONPATH="$PWD"
    python scripts/check_data_pipeline.py
    python scripts/check_data_pipeline.py --pyx data/PyX/pyx.jsonl --d2 data/D2.jsonl

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

from semtrans.utils.config import resolve_data_path
from semtrans.utils.data_utils import (
    build_function_name_blacklist,
    build_stage1_samples,
    filter_by_test_coverage,
    get_pyx_task_type,
    load_pyx_dataset,
    run_decontamination,
    split_samples,
    summarize_samples,
    tokenize_prompt_completion,
    validate_pyx_record,
)
from semtrans.utils.task_pool import build_task_pool, load_d2_records


#: Set by --codebert; controls whether the (slow) CodeBERT stage runs.
CHECK_CODEBERT = False


class Checks:
    """Collects pass/fail results and prints a report."""

    def __init__(self) -> None:
        self.results: List[Dict] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        """Record a single check."""
        self.results.append({"name": name, "passed": bool(condition), "detail": detail})
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
        return bool(condition)

    def report(self) -> int:
        """Print a summary and return the process exit code."""
        failed = [r for r in self.results if not r["passed"]]
        print("\n" + "=" * 70)
        print(f"{len(self.results) - len(failed)}/{len(self.results)} checks passed")
        if failed:
            print("Failed checks:")
            for item in failed:
                print(f"  - {item['name']} :: {item['detail']}")
        print("=" * 70)
        return 0 if not failed else 1


def check_pyx(checks: Checks, pyx_path: str) -> List[Dict]:
    """Validate the PyX schema and build all three Stage I tasks."""
    records = load_pyx_dataset(pyx_path)
    checks.check("PyX records loaded", len(records) > 0, f"{len(records)} records")
    if not records:
        return []

    invalid = [r for r in records[:5000] if validate_pyx_record(r) is not None]
    checks.check(
        "PyX first 5000 records match the documented schema",
        not invalid,
        f"{len(invalid)} invalid",
    )

    # Sample one record per task type from the whole corpus.
    per_task: Dict[str, Dict] = {}
    for record in records:
        task_type = get_pyx_task_type(record)
        if task_type and task_type not in per_task:
            per_task[task_type] = record
        if len(per_task) == 3:
            break
    checks.check(
        "PyX exposes all three task types",
        len(per_task) == 3,
        f"found {sorted(per_task)}",
    )

    sample = list(per_task.values())
    samples = build_stage1_samples(sample, lambda_weight=1.0)
    counts = summarize_samples(samples)
    checks.check(
        "Adaptation emits one sample per record with the right task type",
        counts["total"] == len(sample) and all(counts[t] == 1 for t in ("intent", "forward", "backward")),
        json.dumps(counts),
    )

    weighted = build_stage1_samples(sample, lambda_weight=2.0)
    weights = {s["task_type"]: s["weight"] for s in weighted}
    checks.check(
        "lambda scales forward/backward but not intent",
        weights["intent"] == 1.0 and weights["forward"] == 2.0 and weights["backward"] == 2.0,
        json.dumps(weights),
    )

    stripped = [
        s for s in samples
        if s["task_type"] in ("forward", "backward") and not s["completion"].startswith("[MONOLOGUE]")
    ]
    checks.check(
        "Execution-task completions drop the duplicated [MONOLOGUE] opener",
        len(stripped) == 2,
        f"{len(stripped)}/2 stripped",
    )
    return records


def check_tokenization(checks: Checks, samples: List[Dict]) -> None:
    """Validate prompt/completion tokenization and label masking."""
    try:
        from transformers import AutoTokenizer

        from semtrans.utils.model_utils import resolve_model_reference
    except ImportError:
        checks.check("transformers available", False, "import failed")
        return

    candidates = [
        os.environ.get("SEMTRANS_TOKENIZER_PATH"),
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    ]
    tokenizer = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            resolved = resolve_model_reference(candidate)
            tokenizer = AutoTokenizer.from_pretrained(resolved)
            break
        except Exception:
            continue
    if tokenizer is None:
        checks.check("tokenizer available for tokenization checks", False, "none found")
        return
    checks.check("tokenizer available for tokenization checks", True, tokenizer.name_or_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded = tokenize_prompt_completion(
        tokenizer,
        samples[0]["prompt"],
        samples[0]["completion"],
        max_length=512,
        use_chat_template=True,
    )
    checks.check(
        "input_ids and labels have equal length",
        len(encoded["input_ids"]) == len(encoded["labels"]),
        f"len={len(encoded['input_ids'])}",
    )
    masked = [i for i, label in enumerate(encoded["labels"]) if label == -100]
    supervised = [i for i, label in enumerate(encoded["labels"]) if label != -100]
    checks.check(
        "prompt tokens are masked with -100",
        len(masked) > 0 and (not supervised or max(masked) < min(supervised)),
        f"{len(masked)} masked, {len(supervised)} supervised",
    )
    checks.check(
        "completion tokens are supervised",
        len(supervised) > 0,
        f"{len(supervised)} supervised",
    )


def _local_codebert() -> str:
    """Return a local codebert-base path when one of the known locations exists."""
    candidates = [
        os.environ.get("SEMTRANS_CODEBERT_PATH"),
        os.path.expanduser("~/models/codebert-base"),
        os.path.join(os.getcwd(), "models", "codebert-base"),
    ]
    return next((path for path in candidates if path and os.path.isdir(path)), "")


def _embedding_device() -> str:
    """Use CUDA for the embedding stage when available."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


def _rename_first_function(source: str, new_name: str) -> str:
    """
    Rename the first ``def`` of a source program.

    Args:
        source: Python source.
        new_name: Replacement function name.

    Returns:
        The source with the first function renamed, or the source unchanged when
        it declares no function.
    """
    import re as _re

    return _re.sub(r"\bdef\s+\w+\s*\(", f"def {new_name}(", source, count=1)


def check_decontamination(checks: Checks, d2_path: str) -> None:
    """Run the three-stage decontamination pipeline over real D2 code."""
    records = load_d2_records(d2_path, limit=120)
    checks.check("D2 records loaded", len(records) > 0, f"{len(records)} records")
    if not records:
        return

    tasks, pool_stats = build_task_pool(records, limit=40)
    checks.check(
        "D2 -> Java task pool construction",
        len(tasks) > 0,
        json.dumps(pool_stats.as_dict()),
    )

    # Use a slice of the pool as the "evaluation set" and a disjoint slice with
    # injected near-duplicates as the "training pool", so each stage has work.
    reference = tasks[:5]
    train = tasks[5:]
    if CHECK_CODEBERT and _local_codebert():
        _check_embedding_anisotropy(checks, reference, embedder_cls=None)

    # Two kinds of leakage, each targeting a different filter stage:
    #  * exact copies  -> caught by the function-name blacklist;
    #  * renamed copies -> same structure, different entry name, so only the
    #    MinHash stage can catch them.
    exact_copies = [
        {
            "id": f"exact_{i}_{task['id']}",
            "source_code": task["source_code"],
            "test_cases": task["test_cases"],
            "reference_id": task["id"],
        }
        for i, task in enumerate(reference)
    ]
    renamed_copies = [
        {
            "id": f"renamed_{i}_{task['id']}",
            "source_code": _rename_first_function(
                task["source_code"], f"variant_helper_{i}"
            )
            + "    # slightly different formatting\n",
            "test_cases": task["test_cases"],
            "reference_id": task["id"],
        }
        for i, task in enumerate(reference)
    ]
    pool = train + exact_copies + renamed_copies

    # The coverage filter keeps samples with strictly more than three tests.
    many_tests = [
        dict(task, test_cases=list(task["test_cases"]) * 4) for task in pool
    ]
    coverage_filtered = filter_by_test_coverage(many_tests, min_tests=3)
    checks.check(
        "test-coverage filter keeps samples with more than 3 tests",
        len(coverage_filtered) == len(pool),
        f"{len(pool)} -> {len(coverage_filtered)}",
    )
    sparse = [dict(task, test_cases=list(task["test_cases"])[:1]) for task in pool]
    checks.check(
        "test-coverage filter drops samples with 3 or fewer tests",
        len(filter_by_test_coverage(sparse, min_tests=3)) == 0,
        f"{len(pool)} -> 0",
    )

    blacklist = build_function_name_blacklist(reference)
    checks.check("function-name blacklist is non-empty", len(blacklist) > 0, f"{len(blacklist)} names")

    # The embedding stage needs CodeBERT; it runs only when --codebert is given
    # and the model is available locally.
    embedder = None
    if CHECK_CODEBERT:
        codebert_path = os.environ.get("SEMTRANS_CODEBERT_PATH") or _local_codebert()
        if codebert_path and os.path.exists(codebert_path):
            from semtrans.utils.data_utils import CodeEmbedder

            embedder = CodeEmbedder(
                model_name=codebert_path, device=_embedding_device(), batch_size=8
            )
        else:
            checks.check(
                "CodeBERT available for the embedding stage",
                False,
                "set SEMTRANS_CODEBERT_PATH to a local codebert-base checkout",
            )

    kept, report = run_decontamination(
        pool,
        reference,
        similarity_threshold=0.8,
        use_embedding=embedder is not None,
        embedder=embedder,
    )
    summary = report.as_dict()
    print("    decontamination stages: " + json.dumps(summary))
    counts = [
        summary["initial"],
        summary["after_function_name_blacklist"],
        summary["after_minhash_lsh"],
        summary["after_codebert_embedding"],
    ]
    checks.check(
        "decontamination stages are monotonically non-increasing",
        counts == sorted(counts, reverse=True),
        str(counts),
    )
    checks.check(
        "function-name stage removed the exact copies",
        summary["removed_by_name_blacklist"] > 0,
        f"removed {summary['removed_by_name_blacklist']}",
    )
    checks.check(
        "MinHash stage removed near-duplicates",
        summary["removed_by_minhash"] > 0,
        f"removed {summary['removed_by_minhash']}",
    )
    ids = {item["id"] for item in kept}
    checks.check(
        "no injected exact copy survives decontamination",
        not any(i.startswith("exact_") for i in ids),
        f"{sum(1 for i in ids if i.startswith('exact_'))} kept",
    )
    # A renamed copy of a *short* program legitimately falls below the 0.8
    # Jaccard cut-off, so the correct assertion is that renaming alone does not
    # shield a near-duplicate: every renamed copy whose measured similarity
    # exceeds the threshold must be dropped.
    from semtrans.utils.data_utils import build_minhash_lsh, minhash_jaccard

    by_id = {task["id"]: task for task in reference}
    above_threshold, leaked = 0, 0
    for item in renamed_copies:
        reference_task = by_id[item["reference_id"]]
        _, hashes = build_minhash_lsh([reference_task["source_code"]], shingle_size=5)
        similarity = minhash_jaccard(item["source_code"], hashes, shingle_size=5)
        if similarity > 0.8:
            above_threshold += 1
            if item["id"] in ids:
                leaked += 1
    checks.check(
        "every renamed copy above the Jaccard cut-off is removed",
        above_threshold > 0 and leaked == 0,
        f"{above_threshold} above 0.8, {leaked} leaked, "
        f"{sum(1 for i in ids if i.startswith('renamed_'))} renamed kept in total",
    )


def _background_corpus():
    """A small varied code sample used to estimate the CodeBERT mean direction."""
    return [
        "def mean(xs):\n    return sum(xs) / len(xs)\n",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "class Node:\n    def __init__(self, v):\n        self.v = v\n        self.next = None\n",
        "import json\n\ndef load(p):\n    with open(p) as h:\n        return json.load(h)\n",
        "def is_even(x):\n    return x % 2 == 0\n",
        "def count_words(t):\n    c = {}\n    for w in t.split():\n        c[w] = c.get(w, 0) + 1\n    return c\n",
        "def merge(a, b):\n    return sorted(a + b)\n",
        "def unique(items):\n    return list(dict.fromkeys(items))\n",
        "def parse(s):\n    return [int(p) for p in s.split(',')]\n",
        "def wrap(f):\n    def inner(*a):\n        return f(*a)\n    return inner\n",
    ]


def _check_embedding_anisotropy(checks: Checks, reference, embedder_cls=None) -> None:
    """
    Report the measured CodeBERT cosine scale for raw and mean-centred embeddings.

    This documents *why* the paper's 0.85 cut-off cannot be applied to raw
    cosines: unrelated Python programs are already far above it.
    """
    import torch

    from semtrans.utils.data_utils import CodeEmbedder

    path = os.environ.get("SEMTRANS_CODEBERT_PATH") or _local_codebert()
    codes = [task["source_code"] for task in reference]
    if len(codes) < 2:
        return

    raw = CodeEmbedder(model_name=path, device=_embedding_device(), batch_size=8)
    raw_embeddings = raw.encode(codes)
    raw_pair = float(torch.mm(raw_embeddings[1:2], raw_embeddings[0:1].T))

    centred = CodeEmbedder(
        model_name=path, device=_embedding_device(), batch_size=8, center=True
    )
    # The mean direction must be estimated on a broad sample of code; the
    # reference pool alone (5 programs) is too small to be meaningful.
    centred.fit_reference(codes + _background_corpus())
    centred_embeddings = centred.encode(codes)
    centred_pair = float(torch.mm(centred_embeddings[1:2], centred_embeddings[0:1].T))

    print(
        f"    CodeBERT cosine between two different D2 programs: "
        f"raw={raw_pair:.3f} vs mean-centred={centred_pair:.3f}"
    )
    checks.check(
        "raw CodeBERT cosines on distinct programs exceed the paper's 0.85 cut-off",
        raw_pair > 0.85,
        f"raw={raw_pair:.3f}",
    )
    checks.check(
        "mean-centred CodeBERT cosines separate distinct programs",
        centred_pair < 0.85,
        f"centred={centred_pair:.3f}",
    )


def check_split(checks: Checks) -> None:
    """Validate the deterministic train/val split."""
    samples = [{"id": str(i)} for i in range(20)]
    first = split_samples(samples, train_ratio=0.75, seed=7)
    second = split_samples(samples, train_ratio=0.75, seed=7)
    checks.check(
        "split is deterministic for a fixed seed",
        [s["id"] for s in first[0]] == [s["id"] for s in second[0]],
    )
    checks.check(
        "split is disjoint and complete",
        len(first[0]) == 15
        and len(first[1]) == 5
        and not ({s["id"] for s in first[0]} & {s["id"] for s in first[1]}),
    )


def main(argv=None) -> int:
    """Run every data-layer check."""
    parser = argparse.ArgumentParser(description="Check the SemTrans data pipeline")
    parser.add_argument("--pyx", default="data/PyX/pyx.jsonl", help="Path to pyx.jsonl")
    parser.add_argument("--d2", default="data/D2.jsonl", help="Path to D2.jsonl")
    parser.add_argument("--codebert", action="store_true",
                        help="Include the CodeBERT cosine stage (slow)")
    args = parser.parse_args(argv)

    global CHECK_CODEBERT
    CHECK_CODEBERT = args.codebert

    checks = Checks()

    pyx_path = resolve_data_path(args.pyx, kind="pyx")
    if not pyx_path:
        checks.check("PyX dataset located", False, f"looked for {args.pyx!r}")
        return checks.report()

    print("=" * 70)
    print("PYX ADAPTATION")
    print("=" * 70)
    records = check_pyx(checks, pyx_path)

    print("\n" + "=" * 70)
    print("TOKENIZATION / LABEL MASKING")
    print("=" * 70)
    if records:
        sample = build_stage1_samples(records[:30], lambda_weight=1.0)
        if sample:
            check_tokenization(checks, sample)

    print("\n" + "=" * 70)
    print("DECONTAMINATION")
    print("=" * 70)
    d2_path = resolve_data_path(args.d2, kind="d2")
    if d2_path:
        check_decontamination(checks, d2_path)
    else:
        checks.check("D2 dataset located", False, f"looked for {args.d2!r}")

    print("\n" + "=" * 70)
    print("SPLITTING")
    print("=" * 70)
    check_split(checks)
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
