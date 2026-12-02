"""Standalone JaCoCo coverage analysis for CodeNet Java reference implementations.

CodeNet does ship Java reference code (evaluation_dataset/codenet/Java/Code/),
so branch/line coverage of its stdin/stdout test pairs is measurable even
though the benchmark adapter does not use the reference implementations.
This script compiles each reference program, runs it under the JaCoCo agent
with the task's stdin test case, and aggregates line/branch coverage.
"""

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODENET = REPO / "evaluation_dataset" / "codenet"
CODE_DIR = CODENET / "Java" / "Code"
TEST_DIR = CODENET / "Java" / "TestCases"
AGENT = REPO / "tools" / "jacoco" / "jacocoagent.jar"
CLI = REPO / "tools" / "jacoco" / "jacococli.jar"
OUT = REPO / "outputs" / "coverage" / "jacoco_codenet.json"


def run_task(java_file: Path) -> dict:
    task_id = java_file.stem
    in_file = TEST_DIR / f"{task_id}_in.txt"
    if not in_file.exists():
        return {"id": task_id, "error": "no stdin test case"}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # CodeNet files declare `public class Main` but are named s*.java;
        # Java requires the public class name to match the file name.
        main_java = tmp / "Main.java"
        main_java.write_text(java_file.read_text())
        compile_result = subprocess.run(
            ["javac", str(main_java)],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if compile_result.returncode != 0:
            return {"id": task_id, "error": f"compile: {compile_result.stderr[:200]}"}

        # Run under JaCoCo agent with the stdin test case.
        exec_file = tmp / "coverage.exec"
        class_name = "Main"
        with open(in_file, "rb") as stdin_data:
            run_result = subprocess.run(
                [
                    "java",
                    f"-javaagent:{AGENT}=destfile={exec_file}",
                    "-cp",
                    str(tmp),
                    class_name,
                ],
                stdin=stdin_data,
                capture_output=True,
                timeout=20,
            )
        if not exec_file.exists():
            return {"id": task_id, "error": f"no coverage exec (exit {run_result.returncode})"}

        # Generate XML report.
        report_xml = tmp / "coverage.xml"
        report_result = subprocess.run(
            [
                "java",
                "-jar",
                str(CLI),
                "report",
                str(exec_file),
                "--classfiles",
                str(tmp),
                "--xml",
                str(report_xml),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not report_xml.exists():
            return {"id": task_id, "error": f"report failed: {report_result.stderr[:200]}"}

        # Parse coverage counters.
        tree = ET.parse(report_xml)
        root = tree.getroot()
        counters = {}
        for counter in root.findall("counter"):
            ctype = counter.get("type")
            if ctype in ("LINE", "BRANCH"):
                counters[ctype] = {
                    "covered": int(counter.get("covered", 0)),
                    "missed": int(counter.get("missed", 0)),
                }
        line = counters.get("LINE", {})
        branch = counters.get("BRANCH", {})
        line_total = line.get("covered", 0) + line.get("missed", 0)
        branch_total = branch.get("covered", 0) + branch.get("missed", 0)
        return {
            "id": task_id,
            "line_coverage": line.get("covered", 0) / line_total if line_total else None,
            "branch_coverage": branch.get("covered", 0) / branch_total if branch_total else None,
            "line_covered": line.get("covered", 0),
            "line_total": line_total,
            "branch_covered": branch.get("covered", 0),
            "branch_total": branch_total,
        }


def main():
    java_files = sorted(CODE_DIR.glob("s*.java"))
    print(f"Found {len(java_files)} CodeNet Java reference implementations")
    results = []
    for i, java_file in enumerate(java_files):
        result = run_task(java_file)
        results.append(result)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(java_files)} done")

    valid = [r for r in results if "error" not in r]
    line_covs = [r["line_coverage"] for r in valid if r["line_coverage"] is not None]
    branch_covs = [r["branch_coverage"] for r in valid if r["branch_coverage"] is not None]

    def stats(values):
        if not values:
            return {"mean": None, "std": None, "min": None, "max": None}
        import statistics
        return {
            "mean": round(statistics.mean(values), 4),
            "std": round(statistics.stdev(values) if len(values) > 1 else 0.0, 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }

    summary = {
        "benchmark": "codenet",
        "total_tasks": len(results),
        "successful": len(valid),
        "failed": len(results) - len(valid),
        "line_coverage": stats(line_covs),
        "branch_coverage": stats(branch_covs),
        "note": "CodeNet Java reference implementations measured directly with JaCoCo agent",
        "failures": [r for r in results if "error" in r],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
