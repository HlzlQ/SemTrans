"""
Tests for the JaCoCo coverage module (reviewer concern #9).

The XML parser is tested against a synthetic report; the end-to-end
measurement runs real javac/java/JaCoCo and is skipped when the jars or the
JDK are unavailable.
"""

from __future__ import annotations

import os

import pytest

from semtrans.utils.jacoco_coverage import (
    default_jacoco_paths,
    jacoco_available,
    measure_coverage,
    measure_stdio_coverage,
    parse_coverage_xml,
    parse_coverage_xml_sourcefile,
)
from semtrans.utils.java_runner import java_available

_SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<report name="test">
  <package name="">
    <class name="Solution" sourcefilename="Solution.java">
      <counter type="LINE" missed="2" covered="8"/>
      <counter type="BRANCH" missed="1" covered="3"/>
    </class>
    <class name="Main" sourcefilename="Main.java">
      <counter type="LINE" missed="0" covered="20"/>
    </class>
  </package>
</report>
"""


def test_parse_coverage_xml_extracts_target_class(tmp_path):
    path = tmp_path / "report.xml"
    path.write_text(_SAMPLE_XML, encoding="utf-8")
    result = parse_coverage_xml(str(path), "Solution")
    assert result["line_covered"] == 8 and result["line_missed"] == 2
    assert result["line_rate"] == pytest.approx(0.8)
    assert result["branch_rate"] == pytest.approx(0.75)


def test_parse_coverage_xml_sourcefile_aggregates_all_program_classes(tmp_path):
    path = tmp_path / "report.xml"
    text = _SAMPLE_XML.replace(
        "</package>",
        '<class name="Solution$Helper" sourcefilename="Solution.java">'
        '<counter type="LINE" missed="1" covered="1"/>'
        '<counter type="BRANCH" missed="0" covered="1"/>'
        '</class></package>',
    )
    path.write_text(text, encoding="utf-8")
    result = parse_coverage_xml_sourcefile(str(path), "Solution.java")
    assert result["classes_included"] == 2
    assert result["line_covered"] == 9 and result["line_missed"] == 3
    assert result["branch_covered"] == 4 and result["branch_missed"] == 1
    assert result["line_rate"] == pytest.approx(0.75)
    assert result["branch_rate"] == pytest.approx(0.8)


def test_parse_coverage_xml_missing_class_raises(tmp_path):
    path = tmp_path / "report.xml"
    path.write_text(_SAMPLE_XML, encoding="utf-8")
    with pytest.raises(ValueError):
        parse_coverage_xml(str(path), "Nope")


@pytest.mark.skipif(
    not (java_available() and jacoco_available()),
    reason="requires JDK and the JaCoCo jars (tools/jacoco/)",
)
def test_measure_coverage_end_to_end():
    solution = (
        "class Solution {\n"
        "    public int clamp(int x) {\n"
        "        if (x < 0) { return 0; }\n"
        "        return x;\n"
        "    }\n"
        "}\n"
    )
    harness = (
        "public class Main {\n"
        "    public static void main(String[] args) {\n"
        "        Solution s = new Solution();\n"
        "        if (s.clamp(5) != 5) { throw new AssertionError(); }\n"
        "        if (s.clamp(-1) != 0) { throw new AssertionError(); }\n"
        "    }\n"
        "}\n"
    )
    result = measure_coverage(solution, harness)
    assert result["class"] == "Solution"
    assert result["line_rate"] == pytest.approx(1.0)
    assert result["branch_rate"] == pytest.approx(1.0)


@pytest.mark.skipif(
    not (java_available() and jacoco_available()),
    reason="requires JDK and the JaCoCo jars (tools/jacoco/)",
)
def test_measure_coverage_detects_uncovered_branch():
    solution = (
        "class Solution {\n"
        "    public int clamp(int x) {\n"
        "        if (x < 0) { return 0; }\n"
        "        return x;\n"
        "    }\n"
        "}\n"
    )
    harness = (
        "public class Main {\n"
        "    public static void main(String[] args) {\n"
        "        Solution s = new Solution();\n"
        "        if (s.clamp(5) != 5) { throw new AssertionError(); }\n"
        "    }\n"
        "}\n"
    )
    result = measure_coverage(solution, harness)
    assert result["branch_missed"] >= 1
    assert result["branch_rate"] < 1.0


@pytest.mark.skipif(
    not (java_available() and jacoco_available()),
    reason="requires JDK and the JaCoCo jars (tools/jacoco/)",
)
def test_measure_stdio_coverage_uses_public_main_and_aggregates_helpers():
    source = (
        "import java.util.Scanner;\n"
        "class Helper { static int increment(int x) { return x + 1; } }\n"
        "public class Main {\n"
        "  public static void main(String[] args) {\n"
        "    System.out.println(Helper.increment(new Scanner(System.in).nextInt()));\n"
        "  }\n"
        "}\n"
    )
    result = measure_stdio_coverage(source, "1\n", "2\n")
    assert result["source_file"] == "Main.java"
    assert result["classes_included"] == 2
    assert result["line_covered"] >= 2
    assert result["line_total"] == result["line_covered"] + result["line_missed"]
