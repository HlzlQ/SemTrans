"""
Statistics helpers for multi-seed aggregation and audit scoring.

Pure functions only; the CLI wrappers live in ``scripts/aggregate_seeds.py``
and ``scripts/audit_sample.py``.  These back the reviewer requests for
variance over multiple runs (mean +/- std, concern #7) and the
false-acceptance audit with inter-annotator agreement (Cohen's kappa,
concern #9).
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """
    Return ``(mean, sample_std)`` of ``values``.

    The sample standard deviation (n-1 denominator) is 0.0 for a single value,
    so one-seed runs still produce a well-formed report.
    """
    values = [float(v) for v in values]
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def aggregate_metric(records: Sequence[Dict], key: str = "ca@1") -> Dict:
    """
    Aggregate one metric across run records (e.g. per-seed metrics files).

    Args:
        records: Dictionaries that all contain ``key`` with a numeric value.
        key: Metric name (``ca@1``, ``pass@1``, ...).

    Returns:
        Summary with ``n``, ``mean``, ``std``, ``min``, ``max`` and the raw
        ``values``.
    """
    values = [float(record[key]) for record in records if key in record]
    mean, std = mean_std(values)
    return {
        "metric": key,
        "n": len(values),
        "mean": mean,
        "std": std,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
        "values": values,
    }


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """
    Cohen's kappa between two annotators' categorical labels.

    Args:
        labels_a: Labels from annotator 1.
        labels_b: Labels from annotator 2 (same order and length).

    Returns:
        Kappa in [-1, 1]; 0.0 when both annotators use a single constant
        label (agreement is then trivially perfect -> kappa 1.0 if the
        constants agree, else 0.0).

    Raises:
        ValueError: On length mismatch or empty input.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("annotator label lists must have the same length")
    n = len(labels_a)
    if n == 0:
        raise ValueError("no annotations to score")
    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    expected = 0.0
    for category in categories:
        pa = sum(1 for a in labels_a if a == category) / n
        pb = sum(1 for b in labels_b if b == category) / n
        expected += pa * pb
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def false_acceptance_rate(labels: Sequence[str], positive: str = "correct") -> float:
    """
    Fraction of test-passing translations judged *not* ``positive``.

    Args:
        labels: Audit labels for test-passing translations.
        positive: Label meaning "genuinely correct".

    Returns:
        The false acceptance rate in [0, 1] (0.0 for empty input).
    """
    labels = list(labels)
    if not labels:
        return 0.0
    incorrect = sum(1 for label in labels if label != positive)
    return incorrect / len(labels)


def summarize_counts(counts: Sequence[int]) -> Dict:
    """
    Descriptive statistics of per-task test counts (coverage proxy).

    Args:
        counts: Number of test cases per benchmark task.

    Returns:
        Dict with ``n``, ``mean``, ``median``, ``min``, ``max`` and a
        sorted ``distribution`` mapping count -> number of tasks.
    """
    counts = sorted(int(c) for c in counts)
    if not counts:
        return {"n": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0,
                "distribution": {}}
    mid = len(counts) // 2
    median = (
        counts[mid]
        if len(counts) % 2
        else (counts[mid - 1] + counts[mid]) / 2
    )
    distribution: Dict[str, int] = {}
    for count in counts:
        distribution[str(count)] = distribution.get(str(count), 0) + 1
    return {
        "n": len(counts),
        "mean": sum(counts) / len(counts),
        "median": median,
        "min": counts[0],
        "max": counts[-1],
        "distribution": distribution,
    }


def select_audit_rows(
    rows: Sequence[Dict],
    n: int,
    seed: int = 42,
    predicate: Optional[str] = None,
) -> List[Dict]:
    """
    Deterministically sample ``n`` audit rows from evaluation results.

    Args:
        rows: Per-task result rows (evaluate.py ``*_results.jsonl``).
        n: Sample size (capped at the number of eligible rows).
        seed: Sampling seed.
        predicate: ``"passed"`` (default) keeps only test-passing rows;
            ``None`` samples from all rows.

    Returns:
        Sampled rows with empty ``annotator1``/``annotator2`` fields appended.
    """
    eligible = [
        row for row in rows if predicate is None or bool(row.get(predicate))
    ]
    n = max(0, min(int(n), len(eligible)))
    sampled = random.Random(seed).sample(eligible, n) if n else []
    return [
        dict(row, annotator1="", annotator2="")
        for row in sampled
    ]
