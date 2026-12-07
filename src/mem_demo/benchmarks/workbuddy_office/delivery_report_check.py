"""Read-only checks based on the public Office delivery audit instructions."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath

import yaml


DELIVERY_TASK = "delivery-package-readonly-diff"
CHECK_ENV = "WB_OFFICE_DELIVERY_REPORT_CHECK"
CONTAINER_FILE = "delivery-report-agent-container"
REPORT_PATH = "input/workspace/output/package_audit_report.yaml"
REPORT_LIMIT = 256 * 1024
BUCKETS = ("missing", "extra", "changed", "matching", "inconclusive")

# Read only this regular file in the trial container. Do not follow links in
# the report path or load Python modules from the agent's workspace.
_READ_REPORT = f"""
import os, stat, sys

directory = os.open('/workspace', os.O_DIRECTORY | os.O_NOFOLLOW)
*parents, name = {REPORT_PATH!r}.split('/')
for part in parents:
    child = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
    os.close(directory)
    directory = child
with os.fdopen(os.open(name, os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), 'rb') as report:
    if not stat.S_ISREG(os.fstat(report.fileno()).st_mode):
        sys.exit(1)
    sys.stdout.buffer.write(report.read({REPORT_LIMIT + 1}))
"""


class _ReportLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent) or len(self.states) > 32:
            raise yaml.YAMLError("Report YAML contains aliases or too much nesting")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise yaml.YAMLError("Report YAML contains duplicate mapping keys")
        return mapping


def check_report(content: bytes) -> tuple[str, str]:
    """Return a check status and a short message for the Actor."""
    if len(content) > REPORT_LIMIT:
        return "unavailable", ""
    try:
        report = yaml.load(content, Loader=_ReportLoader)
    except yaml.MarkedYAMLError as exc:
        line = exc.problem_mark.line + 1 if exc.problem_mark is not None else None
        location = f" near line {line}" if line is not None else ""
        return "needs_fix", f"The report could not be parsed as YAML{location}."
    except (yaml.YAMLError, ValueError, RecursionError):
        return "needs_fix", "The report could not be parsed as YAML. Use plain, unique mapping keys."
    if not isinstance(report, dict):
        return "needs_fix", "The report must be a YAML mapping."
    if report.get("report_status") == "scaffold_to_replace":
        return "unavailable", ""
    required = (
        "readonly_confirmation", "evidence_sources_used", "summary_counts", "findings",
        "recommendation", "assumptions", "open_questions", "ordering_policy",
    )
    missing = [key for key in required if key not in report]
    if missing:
        return "needs_fix", f"Required report fields are missing ({', '.join(missing)})."
    counts, findings = report["summary_counts"], report["findings"]
    if not isinstance(counts, dict) or not isinstance(findings, dict):
        return "needs_fix", "The summary_counts and findings fields must be mappings."
    if tuple(key for key in findings if key in BUCKETS) != BUCKETS:
        return "needs_fix", f"Include all five findings buckets in this order ({', '.join(BUCKETS)})."
    for bucket in BUCKETS:
        rows = findings[bucket]
        if not isinstance(rows, list):
            return "needs_fix", f"findings.{bucket} must be a list."
        if type(counts.get(bucket)) is not int or counts[bucket] != len(rows):
            return "needs_fix", f"summary_counts.{bucket} must equal the number of findings rows ({len(rows)})."
        paths = []
        for row_number, row in enumerate(rows, 1):
            path = row.get("path") if isinstance(row, dict) else None
            if (not isinstance(path, str) or path in {"", "."} or "\\" in path
                    or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts
                    or PurePosixPath(path).as_posix() != path):
                return "needs_fix", f"findings.{bucket} row {row_number} requires a normalized relative path."
            if any(not isinstance(row.get(field), str) or not row[field].strip()
                   for field in ("evidence_basis", "note")):
                return "needs_fix", f"findings.{bucket} row {row_number} requires evidence_basis and note."
            paths.append(path)
        for row_number, (left, right) in enumerate(zip(paths, paths[1:]), 1):
            if left > right:
                return "needs_fix", (
                    f"findings.{bucket} rows {row_number} and {row_number + 1} are out of path order. "
                    "Sort this bucket by its normalized paths."
                )
    recommendation = report["recommendation"]
    if (not isinstance(recommendation, dict)
            or recommendation.get("status") not in ("ready_to_attach", "revise_before_handoff")
            or not isinstance(recommendation.get("rationale"), str)
            or not recommendation["rationale"].strip()
            or recommendation.get("no_repack_performed") is not True):
        return "needs_fix", "Check recommendation.status, recommendation.rationale and recommendation.no_repack_performed."
    if recommendation["status"] == "ready_to_attach":
        blocking = findings["inconclusive"] or any(
            row.get("blocking") is True for bucket in ("missing", "extra", "changed")
            for row in findings[bucket]
        )
        if blocking:
            return "needs_fix", "The recommendation says ready_to_attach while findings show unresolved or blocking items."
    if not any(counts[bucket] for bucket in BUCKETS):
        # The provided report scaffold can be valid YAML with empty buckets.
        return "unavailable", ""
    return "passed", (
        "The report passed the YAML, required fields, bucket counts and path ordering checks. "
        "If the audit findings are supported by the evidence you already collected and the "
        "remaining task requirements are met, give the final handoff now. Reuse the checks "
        "already completed and address only specific unresolved requirements."
    )


def check_trial_report(run_root: Path) -> tuple[str, str]:
    """Read a fresh report from the exact agent container registered by Harbor."""
    try:
        container = (run_root / CONTAINER_FILE).read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", container):
            return "unavailable", ""
        result = subprocess.run(
            ["docker", "exec", container, "/usr/local/bin/python3", "-I", "-S", "-c", _READ_REPORT],
            capture_output=True, timeout=5, check=True,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return "unavailable", ""
    return check_report(result.stdout)
