"""
JaCoCo line/branch coverage measurement for benchmark test suites.

Reviewer concern #9 asks for test coverage, not just test counts.  This module
runs each benchmark's *reference* implementation against its own harness under
the JaCoCo agent and parses the XML report, yielding per-task line and branch
coverage of the ``Solution`` class.  Coverage of the reference characterises
the test suite itself, independent of any model output.

Whole-program stdin/stdout references are also supported. In that mode all
classes belonging to the program's source file are aggregated, and output is
checked with the same whitespace normalization as the Java stdio verifier.

The agent and CLI jars are expected at ``tools/jacoco/jacocoagent.jar`` and
``tools/jacoco/jacococli.jar`` (repository-relative), overridable with the
``SEMTRANS_JACOCO_AGENT`` / ``SEMTRANS_JACOCO_CLI`` environment variables.
Download:

    curl -L -o tools/jacoco/jacocoagent.jar \\
      https://repo1.maven.org/maven2/org/jacoco/org.jacoco.agent/0.8.12/org.jacoco.agent-0.8.12-runtime.jar
    curl -L -o tools/jacoco/jacococli.jar \\
      https://repo1.maven.org/maven2/org/jacoco/org.jacoco.cli/0.8.12/org.jacoco.cli-0.8.12-nodeps.jar
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple

from semtrans.utils.java_runner import (
    _run,
    compile_sources,
    extract_java_code,
    java_available,
    prepare_solution_source,
)

logger = logging.getLogger(__name__)


def default_jacoco_paths() -> Tuple[str, str]:
    """Resolve ``(agent_jar, cli_jar)`` from env vars or the repo default."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    agent = os.environ.get(
        "SEMTRANS_JACOCO_AGENT",
        os.path.join(repo_root, "tools", "jacoco", "jacocoagent.jar"),
    )
    cli = os.environ.get(
        "SEMTRANS_JACOCO_CLI",
        os.path.join(repo_root, "tools", "jacoco", "jacococli.jar"),
    )
    return agent, cli


def jacoco_available(agent_path: Optional[str] = None, cli_path: Optional[str] = None) -> bool:
    """Return True when java, javac and both JaCoCo jars are usable."""
    if not java_available():
        return False
    if agent_path is None or cli_path is None:
        agent_path, cli_path = default_jacoco_paths()
    return os.path.isfile(agent_path) and os.path.isfile(cli_path)


def parse_coverage_xml(xml_path: str, class_name: str) -> Dict[str, float]:
    """
    Parse a JaCoCo XML report and extract LINE/BRANCH counters of one class.

    Args:
        xml_path: Path to the XML report.
        class_name: Class whose counters are read (e.g. ``Solution``).

    Returns:
        Dict with ``line_covered``, ``line_missed``, ``branch_covered``,
        ``branch_missed``, ``line_rate`` and ``branch_rate`` (rates in [0, 1];
        ``branch_rate`` is 1.0 when the class has no branches).

    Raises:
        ValueError: If the class is absent from the report.
    """
    tree = ET.parse(xml_path)
    for element in tree.getroot().iter("class"):
        name = element.get("name", "").split("/")[-1]
        if name != class_name:
            continue
        counters = {
            counter.get("type"): counter
            for counter in element.findall("counter")
        }
        line = counters.get("LINE")
        if line is None:
            break
        line_covered = int(line.get("covered", 0))
        line_missed = int(line.get("missed", 0))
        branch = counters.get("BRANCH")
        branch_covered = int(branch.get("covered", 0)) if branch is not None else 0
        branch_missed = int(branch.get("missed", 0)) if branch is not None else 0
        line_total = line_covered + line_missed
        branch_total = branch_covered + branch_missed
        return {
            "class": class_name,
            "line_covered": line_covered,
            "line_missed": line_missed,
            "branch_covered": branch_covered,
            "branch_missed": branch_missed,
            "line_rate": line_covered / line_total if line_total else 1.0,
            "branch_rate": branch_covered / branch_total if branch_total else 1.0,
        }
    raise ValueError(f"class {class_name!r} not found in JaCoCo report {xml_path}")


def parse_coverage_xml_sourcefile(xml_path: str, source_filename: str) -> Dict[str, float]:
    """Aggregate LINE/BRANCH counters for every class from one source file."""
    tree = ET.parse(xml_path)
    line_covered = line_missed = branch_covered = branch_missed = 0
    matched = 0
    for element in tree.getroot().iter("class"):
        if element.get("sourcefilename") != source_filename:
            continue
        matched += 1
        counters = {
            counter.get("type"): counter
            for counter in element.findall("counter")
        }
        line = counters.get("LINE")
        if line is not None:
            line_covered += int(line.get("covered", 0))
            line_missed += int(line.get("missed", 0))
        branch = counters.get("BRANCH")
        if branch is not None:
            branch_covered += int(branch.get("covered", 0))
            branch_missed += int(branch.get("missed", 0))
    if not matched:
        raise ValueError(f"source file {source_filename!r} not found in JaCoCo report {xml_path}")
    line_total = line_covered + line_missed
    branch_total = branch_covered + branch_missed
    return {
        "source_file": source_filename,
        "classes_included": matched,
        "line_covered": line_covered,
        "line_missed": line_missed,
        "branch_covered": branch_covered,
        "branch_missed": branch_missed,
        "line_rate": line_covered / line_total if line_total else 1.0,
        "branch_rate": branch_covered / branch_total if branch_total else 1.0,
    }


def measure_coverage(
    solution_source: str,
    main_source: str,
    agent_path: Optional[str] = None,
    cli_path: Optional[str] = None,
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> Dict[str, float]:
    """
    Measure line/branch coverage of ``solution_source`` under ``main_source``.

    Args:
        solution_source: Java reference implementation (a ``Solution`` class).
        main_source: The benchmark's ``Main`` test harness.
        agent_path: JaCoCo agent jar (defaults to :func:`default_jacoco_paths`).
        cli_path: JaCoCo CLI jar.
        compile_timeout: ``javac`` timeout in seconds.
        run_timeout: Harness execution timeout in seconds.

    Returns:
        The :func:`parse_coverage_xml` result.

    Raises:
        RuntimeError: On compilation failure, harness failure, or a missing
            JaCoCo execution file.
        FileNotFoundError: If the jars are missing.
    """
    if agent_path is None or cli_path is None:
        agent_path, cli_path = default_jacoco_paths()
    if not (os.path.isfile(agent_path) and os.path.isfile(cli_path)):
        raise FileNotFoundError(
            f"JaCoCo jars not found (agent={agent_path}, cli={cli_path}); "
            "see this module's docstring for download commands"
        )

    class_name, solution = prepare_solution_source(solution_source)
    with tempfile.TemporaryDirectory(prefix="semtrans_jacoco_") as workdir:
        ok, _, error = compile_sources(
            {f"{class_name}.java": solution, "Main.java": main_source},
            workdir,
            timeout=compile_timeout,
        )
        if not ok:
            raise RuntimeError(f"coverage compile failed: {error[:400]}")

        exec_path = os.path.join(workdir, "jacoco.exec")
        returncode, stdout, stderr, timed_out = _run(
            [
                "java",
                "-XX:+UseSerialGC",
                "-Xss16m",
                f"-javaagent:{agent_path}=destfile={exec_path},append=false",
                "-cp",
                workdir,
                "Main",
            ],
            cwd=workdir,
            timeout=run_timeout,
        )
        if timed_out or returncode != 0:
            raise RuntimeError(
                f"coverage harness failed (timeout={timed_out}): "
                f"{(stdout + stderr)[-400:]}"
            )
        if not os.path.isfile(exec_path):
            raise RuntimeError("JaCoCo exec file was not produced")

        xml_path = os.path.join(workdir, "report.xml")
        returncode, stdout, stderr, timed_out = _run(
            [
                "java", "-jar", cli_path, "report", exec_path,
                "--classfiles", workdir, "--xml", xml_path,
            ],
            cwd=workdir,
            timeout=compile_timeout,
        )
        if timed_out or returncode != 0 or not os.path.isfile(xml_path):
            raise RuntimeError(
                f"jacococli report failed: {(stdout + stderr)[-400:]}"
            )
        with open(xml_path, "r", encoding="utf-8") as handle:
            xml_text = handle.read()

    # Parse after the tempdir closes: keep the XML text, not the path.
    with tempfile.NamedTemporaryFile(
        "w", suffix=".xml", delete=False, encoding="utf-8"
    ) as handle:
        handle.write(xml_text)
        temp_xml = handle.name
    try:
        return parse_coverage_xml(temp_xml, class_name)
    finally:
        os.unlink(temp_xml)


def measure_stdio_coverage(
    source_code: str,
    stdin: str,
    expected_stdout: str,
    agent_path: Optional[str] = None,
    cli_path: Optional[str] = None,
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> Dict[str, float]:
    """Measure all classes in one Java stdio reference under its supplied test."""
    if agent_path is None or cli_path is None:
        agent_path, cli_path = default_jacoco_paths()
    if not (os.path.isfile(agent_path) and os.path.isfile(cli_path)):
        raise FileNotFoundError("JaCoCo jars are required for stdio coverage")
    source = re.sub(
        r"^\s*package\s+[\w.]+\s*;", "", extract_java_code(source_code),
        flags=re.MULTILINE,
    ).strip()
    public = re.search(r"\bpublic\s+(?:(?:final|abstract)\s+)*class\s+(\w+)", source)
    classes = re.findall(r"\b(?:public\s+|final\s+|abstract\s+)*class\s+(\w+)", source)
    if not classes:
        raise ValueError("Java stdio reference declares no class")
    class_name = public.group(1) if public else classes[0]
    source_filename = f"{class_name}.java"
    with tempfile.TemporaryDirectory(prefix="semtrans_jacoco_stdio_") as workdir:
        ok, _, error = compile_sources(
            {source_filename: source}, workdir, timeout=compile_timeout
        )
        if not ok:
            raise RuntimeError(f"stdio coverage compile failed: {error[:400]}")
        exec_path = os.path.join(workdir, "jacoco.exec")
        returncode, stdout, stderr, timed_out = _run(
            [
                "java", "-XX:+UseSerialGC", "-Xss16m",
                f"-javaagent:{agent_path}=destfile={exec_path},append=false",
                "-cp", workdir, class_name,
            ],
            cwd=workdir,
            timeout=run_timeout,
            stdin=stdin,
        )
        if timed_out or returncode != 0:
            raise RuntimeError(
                f"stdio coverage execution failed (timeout={timed_out}): "
                f"{(stdout + stderr)[-400:]}"
            )
        def normalize(text: str) -> str:
            return "\n".join(
                line.rstrip() for line in text.replace("\r\n", "\n").splitlines()
            ).rstrip()

        if normalize(stdout) != normalize(expected_stdout):
            raise RuntimeError("stdio reference output differs from the supplied expected output")
        xml_path = os.path.join(workdir, "report.xml")
        returncode, stdout, stderr, timed_out = _run(
            [
                "java", "-jar", cli_path, "report", exec_path,
                "--classfiles", workdir, "--xml", xml_path,
            ],
            cwd=workdir,
            timeout=compile_timeout,
        )
        if timed_out or returncode != 0 or not os.path.isfile(xml_path):
            raise RuntimeError(f"jacococli report failed: {(stdout + stderr)[-400:]}")
        result = parse_coverage_xml_sourcefile(xml_path, source_filename)
        result["line_total"] = result["line_covered"] + result["line_missed"]
        result["branch_total"] = result["branch_covered"] + result["branch_missed"]
        result["coverage_semantics"] = "JaCoCo lines/branches for all classes in the source file"
        return result
