"""Tests for reference-only gcov and coverage.py report filtering."""

import gzip
import json

import pytest

from scripts.directional_coverage import (
    parse_coverage_py_report,
    parse_gcov_report,
)


def test_parse_gcov_excludes_driver_and_computes_branches(tmp_path):
    archive = tmp_path / "candidate.gcov.json.gz"
    payload = {
        "files": [{
            "file": "candidate.cpp",
            "lines": [
                {"line_number": 1, "count": 2, "branches": [
                    {"count": 1}, {"count": 0}
                ]},
                {"line_number": 2, "count": 0, "branches": []},
                {"line_number": 3, "count": 2, "branches": [{"count": 1}]},
            ],
        }]
    }
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    result = parse_gcov_report(archive, "candidate.cpp", reference_end_line=2)
    assert result["line_covered"] == 1
    assert result["line_total"] == 2
    assert result["line_rate"] == pytest.approx(0.5)
    assert result["branch_covered"] == 1
    assert result["branch_total"] == 2
    assert result["branch_rate"] == pytest.approx(0.5)


def test_parse_coverage_py_excludes_driver_statements_and_arcs(tmp_path):
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps({
        "files": {
            "candidate.py": {
                "executed_lines": [1, 3],
                "missing_lines": [2, 4],
                "executed_branches": [[1, 2], [3, 4]],
                "missing_branches": [[1, -1], [3, -1]],
            }
        }
    }), encoding="utf-8")
    result = parse_coverage_py_report(path, "candidate.py", reference_end_line=2)
    assert result["line_covered"] == 1
    assert result["line_total"] == 2
    assert result["line_rate"] == pytest.approx(0.5)
    assert result["branch_covered"] == 1
    assert result["branch_total"] == 2
    assert result["branch_rate"] == pytest.approx(0.5)


def test_zero_denominator_matches_jacoco_convention(tmp_path):
    archive = tmp_path / "candidate.gcov.json.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        json.dump({"files": [{"file": "candidate.cpp", "lines": []}]}, handle)
    result = parse_gcov_report(archive, "candidate.cpp", reference_end_line=10)
    assert result["line_rate"] == 1.0
    assert result["branch_rate"] == 1.0
