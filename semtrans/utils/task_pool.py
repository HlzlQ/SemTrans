"""
Construction of the Stage III unlabeled task pool from D2 records.

A D2 record contains a Python program and its Python unit tests.  Stage III
needs ``(x_j, T_j)``: the source program plus a *Java* test harness.  The
harness is produced by :mod:`semtrans.utils.py2java_tests`, and every translated
harness is validated against the reference Python program before it is allowed
into the pool, so the supervision signal cannot be built on a broken test.

Each task additionally records the *style variants* of its harness.  A variant
compiles only if the model's method signature accepts that container style
(``List``/array/``LinkedList``), and
:func:`semtrans.utils.java_runner.run_java_tests` is tried against each in turn.
"""

from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from semtrans.utils.data_utils import get_test_cases
from semtrans.utils.py2java_tests import (
    build_java_test_cases,
    validate_python_tests,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TaskPoolStats:
    """Counts collected while building the Stage III task pool."""

    total_records: int = 0
    skipped_no_tests: int = 0
    skipped_invalid_reference: int = 0
    skipped_no_variants: int = 0
    usable: int = 0
    variant_histogram: Dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serialisable summary."""
        return {
            "total_records": self.total_records,
            "skipped_no_tests": self.skipped_no_tests,
            "skipped_invalid_reference": self.skipped_invalid_reference,
            "skipped_no_variants": self.skipped_no_variants,
            "usable": self.usable,
            "variant_histogram": {str(k): v for k, v in sorted(self.variant_histogram.items())},
        }


def load_d2_records(data_path: str, limit: Optional[int] = None) -> List[Dict]:
    """
    Load D2 records from JSONL.

    Args:
        data_path: Path to ``D2.jsonl``.
        limit: Optional cap on the number of records.

    Returns:
        List of raw D2 records (``id``, ``python_code``, ``python_test_harness``).
    """
    if not os.path.exists(data_path):
        logger.warning("D2 dataset not found: %s", data_path)
        return []
    records: List[Dict] = []
    with open(data_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    logger.info("Loaded %d D2 records from %s", len(records), data_path)
    return records


def convert_python_test_harness(harness) -> List[str]:
    """
    Normalise the ``python_test_harness`` field to a list of assertion strings.

    D2 stores this field either as a list of assertion statements or as a single
    string with one assertion per line or separated by ``;``.

    Args:
        harness: Raw field value.

    Returns:
        List of assertion statements.
    """
    if harness is None:
        return []
    if isinstance(harness, list):
        return [str(item).strip() for item in harness if str(item).strip()]
    text = str(harness)
    candidates: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("assert"):
            candidates.append(stripped)
        elif "assert" in stripped:
            for part in stripped.split("assert")[1:]:
                candidates.append("assert" + part)
    return candidates


def build_task_pool(
    d2_records: Sequence[Dict],
    limit: Optional[int] = None,
    validate_reference: bool = True,
    styles: Optional[Sequence[str]] = None,
) -> tuple:
    """
    Convert D2 records into Stage III tasks with Java test harnesses.

    Args:
        d2_records: Raw D2 records.
        limit: Optional cap on the number of usable tasks.
        validate_reference: Run the reference Python program against its own
            assertions and drop tasks whose harness is broken.
        styles: Container styles to emit per task.

    Returns:
        Tuple ``(tasks, stats)`` where each task is
        ``{"id", "source_code", "test_cases", "variants", "python_tests"}``.
        ``variants`` is a list of test-case lists, one per usable argument style,
        ordered by the supplied ``styles``.
    """
    stats = TaskPoolStats(total_records=len(d2_records))
    tasks: List[Dict] = []

    for record in d2_records:
        if limit is not None and len(tasks) >= limit:
            break

        source = str(record.get("python_code") or record.get("source_code") or "")
        assertions = convert_python_test_harness(record.get("python_test_harness"))
        if not source.strip() or not assertions:
            stats.skipped_no_tests += 1
            continue

        if validate_reference and not validate_python_tests(source, assertions):
            stats.skipped_invalid_reference += 1
            continue

        if styles:
            variants = build_java_test_cases(source, assertions, styles=styles)
        else:
            variants = build_java_test_cases(source, assertions)
        variants = [variant for variant in variants if variant]
        if not variants:
            stats.skipped_no_variants += 1
            continue

        stats.variant_histogram[len(variants)] = (
            stats.variant_histogram.get(len(variants), 0) + 1
        )
        stats.usable += 1
        tasks.append(
            {
                "id": str(record.get("id", f"d2_{len(tasks)}")),
                "source_code": source,
                "test_cases": variants[0],
                "variants": variants,
                "python_tests": assertions,
            }
        )

    logger.info("Task pool built: %s", json.dumps(stats.as_dict()))
    return tasks, stats


def task_test_cases(task: Dict) -> List[Dict]:
    """
    Return the verification variants of a task.

    Args:
        task: Task produced by :func:`build_task_pool` (or a plain task with a
            single ``test_cases`` list).

    Returns:
        List of test-case lists to try in order.
    """
    variants = task.get("variants")
    if variants:
        return [list(variant) for variant in variants]
    cases = get_test_cases(task)
    return [cases] if cases else []


def load_or_build_task_pool(
    d2_records: Sequence[Dict],
    cache_path: Optional[str] = None,
    **build_kwargs,
) -> tuple:
    """
    Build the Stage III task pool, or load it from a previous build.

    Reference validation executes every D2 program in a subprocess with a
    timeout, so repeated builds are both slow (~10 min at full scale) and
    slightly nondeterministic: borderline programs can pass on one run and
    time out on another, which shifts the pool and therefore the per-rank
    shards. Caching the built pool makes restarts and ablation runs use a
    byte-identical pool and start instantly.

    Args:
        d2_records: Raw D2 records (used only for a count sanity check).
        cache_path: JSON cache file; None disables caching.
        **build_kwargs: Forwarded to :func:`build_task_pool` on a cache miss.

    Returns:
        Same ``(tasks, stats)`` tuple as :func:`build_task_pool`.
    """
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            stats_dict = dict(payload.get("stats", {}))
            tasks = list(payload.get("tasks", []))
            if tasks and int(stats_dict.get("total_records", -1)) == len(d2_records):
                stats = TaskPoolStats(
                    total_records=int(stats_dict.get("total_records", 0)),
                    skipped_no_tests=int(stats_dict.get("skipped_no_tests", 0)),
                    skipped_invalid_reference=int(
                        stats_dict.get("skipped_invalid_reference", 0)
                    ),
                    skipped_no_variants=int(stats_dict.get("skipped_no_variants", 0)),
                    usable=int(stats_dict.get("usable", 0)),
                    variant_histogram={
                        int(key): int(value)
                        for key, value in dict(
                            stats_dict.get("variant_histogram", {})
                        ).items()
                    },
                )
                logger.info(
                    "Loaded task pool from cache %s (%d tasks)", cache_path, len(tasks)
                )
                return tasks, stats
            logger.warning(
                "Ignoring task pool cache %s (record count mismatch)", cache_path
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Ignoring unreadable task pool cache %s: %s", cache_path, exc)
    tasks, stats = build_task_pool(d2_records, **build_kwargs)
    if cache_path and tasks:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp_path = f"{cache_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump({"stats": stats.as_dict(), "tasks": tasks}, handle)
        os.replace(tmp_path, cache_path)
        logger.info("Saved task pool cache to %s (%d tasks)", cache_path, len(tasks))
    return tasks, stats


def split_task_pool(
    tasks: Sequence[Dict],
    heldout_size: int,
    train_size: Optional[int] = None,
    seed: int = 42,
) -> tuple:
    """Deterministically create disjoint self-training and monitoring pools."""
    if heldout_size <= 0:
        raise ValueError("heldout_size must be positive")
    ids = [str(task.get("id", "")) for task in tasks]
    if any(not task_id for task_id in ids):
        raise ValueError("every task must have an id before splitting")
    if len(set(ids)) != len(ids):
        raise ValueError("task IDs must be unique before splitting")
    if len(tasks) <= heldout_size:
        raise ValueError(
            f"need more than {heldout_size} usable tasks to reserve a disjoint monitor set"
        )

    shuffled = list(tasks)
    random.Random(seed).shuffle(shuffled)
    available_train = len(shuffled) - heldout_size
    train_size = available_train if train_size is None else int(train_size)
    if train_size <= 0 or train_size > available_train:
        raise ValueError(
            f"train_size must be in [1, {available_train}] to preserve {heldout_size} held-out tasks"
        )
    training = shuffled[:train_size]
    heldout = shuffled[train_size:train_size + heldout_size]
    if {str(task["id"]) for task in training} & {
        str(task["id"]) for task in heldout
    }:
        raise RuntimeError("internal task split overlap")
    return training, heldout
