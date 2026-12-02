#!/usr/bin/env python3
"""
False-acceptance audit sampler and scorer (reviewer concern #9).

Passing all provided unit tests is evidence of -- not proof of -- semantic
equivalence.  This tool supports the manual audit that quantifies the gap:

1. ``sample`` draws N test-passing translations from one or more
   ``*_results.jsonl`` files (evaluate.py output) into an audit sheet with
   empty annotator fields;
2. two annotators fill ``annotator1``/``annotator2`` with ``correct`` or
   ``incorrect`` (semantic equivalence to the Python source);
3. ``score`` reports the false acceptance rate per annotator and Cohen's
   kappa between them.

::

    export PYTHONPATH="$PWD"

    python scripts/audit_sample.py sample outputs/eval/*_results.jsonl \
        -n 100 --seed 42 --output outputs/audit/audit_sheet.jsonl

    python scripts/audit_sample.py score outputs/audit/audit_sheet_scored.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from semtrans.utils.data_utils import load_jsonl
from semtrans.utils.stats_utils import (
    cohens_kappa,
    false_acceptance_rate,
    select_audit_rows,
)


def _cmd_sample(args) -> int:
    rows: List[Dict] = []
    for path in args.results:
        rows.extend(load_jsonl(path))
    if not rows:
        print("No result rows loaded.")
        return 1
    eligible = [row for row in rows if row.get("passed")]
    print(f"Loaded {len(rows)} rows ({len(eligible)} test-passing).")

    sampled = select_audit_rows(rows, args.n, seed=args.seed, predicate="passed")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        for row in sampled:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"Wrote {len(sampled)} audit rows to {args.output}\n"
        "Fill 'annotator1'/'annotator2' with 'correct' or 'incorrect', then run "
        "'score'."
    )
    return 0


def _cmd_score(args) -> int:
    rows = load_jsonl(args.audit)
    labelled = [
        row
        for row in rows
        if row.get("annotator1") and row.get("annotator2")
    ]
    if not labelled:
        print("No rows with both annotator labels found.")
        return 1

    labels_1 = [row["annotator1"] for row in labelled]
    labels_2 = [row["annotator2"] for row in labelled]
    far_1 = false_acceptance_rate(labels_1)
    far_2 = false_acceptance_rate(labels_2)
    kappa = cohens_kappa(labels_1, labels_2)

    print(f"Scored {len(labelled)} double-annotated rows "
          f"({len(rows) - len(labelled)} rows skipped: missing labels)")
    print(f"False acceptance rate (annotator 1): {far_1 * 100:.2f}%")
    print(f"False acceptance rate (annotator 2): {far_2 * 100:.2f}%")
    print(f"Cohen's kappa: {kappa:.3f}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "n": len(labelled),
                    "false_acceptance_rate_annotator1": far_1,
                    "false_acceptance_rate_annotator2": far_2,
                    "cohens_kappa": kappa,
                },
                handle,
                indent=2,
            )
        print(f"Summary written to {args.output}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """
    Run the audit CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Sample and score a false-acceptance audit of test-passing "
        "translations"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="Draw the audit sample")
    sample.add_argument("results", nargs="+",
                        help="evaluate.py *_results.jsonl files")
    sample.add_argument("-n", type=int, default=100, help="Sample size")
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--output", required=True, help="Audit sheet JSONL")
    sample.set_defaults(func=_cmd_sample)

    score = sub.add_parser("score", help="Score the annotated audit sheet")
    score.add_argument("audit", help="Annotated audit sheet JSONL")
    score.add_argument("--output", default=None, help="Optional summary JSON")
    score.set_defaults(func=_cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
