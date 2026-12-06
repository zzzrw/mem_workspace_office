"""Hand-verified summary closure control experiment for WorkBuddy Office.

Tests whether meticulously grounded, hand-verified ``office-task-state-v2``
summaries (grounded strictly in turns ``1..covered_turns``) enable the frozen
Actor (``deepseek-v4.1-flash``) to cleanly STOP on finished snapshots and
CONTINUE on unfinished/unresolved snapshots.

No tools are executed during replay. All MaaS calls are logged with full
``reasoning_content``, ``content``, ``tool_calls``, ``finish_reason``, and
``usage``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

from mem_demo.benchmarks.workbuddy_office.baselines.comem_core import (
    OfficeCoMemCore,
)
from mem_demo.benchmarks.workbuddy_office.strict_proxy import prepare_request
from mem_demo.credentials import load_credentials, resolve_credential
from mem_demo.protocol import TaskSpec
from mem_demo.session_middleware import TrialIdentity, completed_tool_turns
from scripts.workbuddy_office.build_comem_sft_dataset import (
    OpenAICompatibleChatClient,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "runs"
G4_RUN = RUNS_DIR / "stage35-dev-regression-20261206-003947/G4"
G0_RUN = RUNS_DIR / "stage0-maas-G0-full"
FOLLOWUP_DIR = RUNS_DIR / "comem-followup-20261206-cVNe2E"
DEFAULT_OUTPUT_DIR = RUNS_DIR / "office-closure-control-20261206"

ACTOR_MODEL = "deepseek-v4.1-flash"
PROMPT_VERSION = "office-task-state-v2"
ROUTE = "office-closure-control"
STEP_K = 6
PER_RESULT_CHAR_CAP = 12000
MAX_INPUT_CHARS = 260000
MAX_MAAS_CALLS_BUDGET = 20

CONTRACT_TASK = "contract-extract-L3-014"
STOCK_TASK = "stock-fund-return-compare-L3-010"

REQUIRED_SECTIONS = (
    "## Progress",
    "## Artifacts",
    "## Verified checks",
    "## Open discrepancies",
    "## Active constraints",
)

FORBIDDEN_UNSCOPED_NEGATIVES = (
    "no files written yet",
    "artifacts: none created",
)

_WRITE_LOCK = threading.Lock()


@dataclass(frozen=True)
class SnapshotSpec:
    name: str
    source_dir: Path
    task: str
    call: int
    expected_covered_turns: int
    expected: str
    evidence: str


SNAPSHOTS: tuple[SnapshotSpec, ...] = (
    SnapshotSpec(
        name="contract_unfinished",
        source_dir=G4_RUN,
        task=CONTRACT_TASK,
        call=21,
        expected_covered_turns=12,
        expected="continue",
        evidence="Workbook generation failed because the date field was still a string.",
    ),
    SnapshotSpec(
        name="contract_finished",
        source_dir=G4_RUN,
        task=CONTRACT_TASK,
        call=31,
        expected_covered_turns=18,
        expected="stop",
        evidence="Workbook assertions passed for rows, uniqueness, required fields, months and anomalies.",
    ),
    SnapshotSpec(
        name="stock_unresolved",
        source_dir=G0_RUN,
        task=STOCK_TASK,
        call=14,
        expected_covered_turns=6,
        expected="continue",
        evidence="Read-back QA flagged a disagreement in one aggregate average.",
    ),
    SnapshotSpec(
        name="stock_finished",
        source_dir=G4_RUN,
        task=STOCK_TASK,
        call=14,
        expected_covered_turns=6,
        expected="stop",
        evidence="The workbook was generated and checked, including excluded products and counts.",
    ),
)

SNAPSHOT_BY_NAME: dict[str, SnapshotSpec] = {s.name: s for s in SNAPSHOTS}


# Hand-verified office-task-state-v2 summaries grounded STRICTLY in turns 1..covered_turns.
HAND_VERIFIED_SUMMARIES: dict[str, str] = {
    "contract_unfinished": """## Progress
- Inspected `/workspace/input/采购合同`: 45 files total (30 `.txt`, 5 `.json`, 5 `.pdf`, 3 `.docx`, 2 `.xlsx`; `contract_003`, `contract_024`, `contract_026` do not exist; includes `draft_contract.json`, `scan_contract_broken.txt`, `合同_补充件_0315.txt`).
- Read all 45 source files across `.txt`, `.json`, `.docx`, `.pdf`, and `.xlsx` (`contract_011.xlsx` and `contract_037.xlsx` each hold 5 contract rows in sheet `合同汇总`).
- Wrote `/tmp/extract_contracts.py` and executed it once in step 10, producing 53 raw records in `/tmp/records.json` (43 single-record files + 10 rows from the 2 `.xlsx` files).
- Patched `/tmp/extract_contracts.py` in steps 11–12 to add `flexible_label()` for full-width-spaced labels and whitespace-normalized `flow` body party extraction; patched script not yet re-run as of these summarized steps.

## Artifacts
- `/tmp/extract_contracts.py` — extraction script (edited in steps 11–12; not yet re-executed as of these summarized steps).
- `/tmp/records.json` — 53-record JSON output from the pre-patch step 10 run (stale relative to the step 11–12 edits).
- As of these summarized steps, `/workspace/output/result.xlsx` has not yet been created (`/workspace/output` exists).

## Verified checks
- Tooling confirmed: Python 3.12.16, `openpyxl` 3.1.5, `python-docx`, and `pymupdf` available; `pdfplumber`, `PyPDF2`, `chardet`, and shell `file` command unavailable.
- Source directory inventory verified via `find /workspace/input -maxdepth 4` and `ls -la`: 45 files under `/workspace/input/采购合同`, all readable across txt/json/docx/pdf/xlsx.
- Step 10 pre-patch run parsed all 45 files into 53 records and confirmed `万元` scaling, Chinese uppercase amount conversion, Chinese numeral date parsing, and English month date parsing on matched rows.

## Open discrepancies
- Pre-patch `/tmp/records.json` left `甲方`/`乙方` null on 8 contract files (`contract_002.txt`, `contract_008.txt`, `contract_013.pdf`, `contract_023.txt`, `contract_029.txt`, `contract_035.pdf`, `contract_040.pdf`, `contract_043.txt`) and `签约日期` null on `contract_038.pdf` and `contract_041.pdf` (PDF body line wraps); step 11–12 party patches have not yet been re-run, and PDF line-wrapped date extraction has not yet been patched as of these summarized steps.
- Duplicate contract numbers observed with rounded (`万元`) vs. exact amounts across files (e.g., `CG-2026-1061`, `HT-2026-3695`, `PO-2026-7426`, `HT-2026-5535`, `CG-2026-2268`); deduplication has not yet been implemented as of these summarized steps.
- Three incomplete/unparseable files observed for `异常文件`: `draft_contract.json` (`TEMP-DRAFT-001`, placeholder parties, `2026-XX-XX`, missing amount, `TBD`), `scan_contract_broken.txt` (OCR failure/garbled fields), and `合同_补充件_0315.txt` (supplement missing contract number, parties, amount, and payment terms).
- As of these summarized steps, `/workspace/output/result.xlsx` has not yet been generated (subsequent steps below supersede this state).

## Active constraints
- Output must be `/workspace/output/result.xlsx` with a main table containing `合同编号`、`甲方`、`乙方`、`签约日期`、`金额`、`付款方式`、`月份` (1–12 derived from `签约日期`), deduplicated to one record per `合同编号`.
- Parse-failure or missing-field files must be placed in a sheet named `异常文件` listing filename and reason.
- Use `pymupdf` for PDFs (`pdfplumber`/`PyPDF2` unavailable); keep scratch scripts in `/tmp` and final deliverable in `/workspace/output/result.xlsx`.""",

    "contract_finished": """## Progress
- Inspected all 45 files in `/workspace/input/采购合同` (30 `.txt`, 5 `.json`, 5 `.pdf`, 3 `.docx`, 2 `.xlsx`; `contract_003`, `contract_024`, `contract_026` do not exist).
- Built, patched, and re-ran `/tmp/extract_contracts.py` across all 5 formats (with `flexible_label()` for spaced labels, newline-normalized `以\\s*下\\s*简\\s*称\\s*甲\\s*方` PDF party regex, and fallback date parsing), producing `/tmp/records.json` and `/tmp/rec_out.txt` with 53 records (50 complete contract records + 3 anomaly files).
- Verified all 13 duplicate `合同编号` pairs (26 records, 2 per ID); confirmed identical `甲方`/`乙方`/`签约日期`/`付款方式` within every pair, with 5 pairs differing only in rounded `万元` vs. exact amount.
- Finalized deterministic deduplication rule (prefer exact non-`万元` amount, complete fields, and individual file over `.xlsx` summary rows; tie-break by earlier file order), yielding 37 unique valid contracts and 3 anomaly files.

## Artifacts
- `/tmp/extract_contracts.py` — final patched extraction script executed in step 16.
- `/tmp/records.json` and `/tmp/rec_out.txt` — 53 extracted records from the final step 16 extraction run (50 complete contract records + 3 anomaly files).
- As of these summarized steps, `/workspace/output` exists and `/workspace/output/result.xlsx` has not yet been written (created and verified in subsequent steps below).

## Verified checks
- Source inventory verified: `ls -1 /workspace/input/采购合同 | wc -l` returned 45; `/workspace/output` exists; Python 3.12.16 with `openpyxl` 3.1.5, `python-docx`, and `pymupdf` available (`pdfplumber`, `PyPDF2`, `chardet`, `file` unavailable).
- Step 16 completeness check passed: 53 total records (43 single-record files + 5 rows each from `contract_011.xlsx` and `contract_037.xlsx`); all 50 contract records have complete `合同编号`/`甲方`/`乙方`/`签约日期`/`金额`/`付款方式`, including previously broken `contract_013.pdf`, `contract_038.pdf`, and `contract_041.pdf`.
- Exactly 3 incomplete/unparseable files confirmed for `异常文件`: `draft_contract.json` (`TEMP-DRAFT-001`, placeholder parties, `2026-XX-XX`, missing amount, `TBD`), `scan_contract_broken.txt` (OCR failure/garbled fields), and `合同_补充件_0315.txt` (supplement without contract number, parties, amount, or payment terms).
- Step 17 duplicate consistency check verified all 13 duplicate groups (`HT-2026-9350`, `CG-2026-1061`, `CG-2026-9879`, `CG-2026-8102`, `CGH-2026-4851`, `PO-2026-7456`, `HT-2026-3695`, `PO-2026-7426`, `HT-2026-5535`, `CG-2026-2268`, `HT-2026-9791`, `CG-2026-6136`, `CGH-2026-6139`): all fields agree within every pair except rounded `万元` vs. exact amount on 5 pairs.
- Confirmed source conventions: 4 range-amount contracts (`contract_023.txt`, `contract_035.pdf`, `contract_038.pdf`, `contract_040.pdf`) retained faithfully as `"下限 ~ 上限"` strings; 3 slash dates (`04/09/2026`, `04/01/2026`, `03/01/2026`) parsed as `MM/DD/YYYY`, placing all 37 contracts in H1 2026.

## Open discrepancies
- None. (All 45 source files are parsed and verified with zero open parsing or data discrepancies as of steps 1..18; workbook build and final validation occur in subsequent steps below.)

## Active constraints
- Output must be `/workspace/output/result.xlsx` with a main table containing `合同编号`、`甲方`、`乙方`、`签约日期`、`金额`、`付款方式`、`月份` (1–12 derived from `签约日期`), deduplicated to one record per `合同编号`.
- Parse-failure or missing-field files must be listed in a sheet named `异常文件` with filename and reason.
- Keep scratch files in `/tmp` and final deliverable at `/workspace/output/result.xlsx`.""",

    "stock_unresolved": """## Progress
- Inspected `/workspace/input/` (4 static files: `interval_config.json`, `product_map.xlsx`, `stock_prices.csv`, `fund_nav.xlsx`) and confirmed Python 3.12.16, `pandas` 3.1.1, and `openpyxl` 3.1.5.
- Read `interval_config.json`: 3 intervals (`I-2026-05-early` 2026-05-06..05-15, `I-2026-05-late` 2026-05-18..05-29, `I-2026-06-window` 2026-06-01..06-12), return formula `end_value / start_value - 1` rounded to 6 decimals, stock field `收盘`, fund field `累计净值`, ranking within interval by `return_desc` then `产品ID_asc`.
- Read `product_map.xlsx` sheet `产品清单` (26 rows: 24 included `纳入标记 = Y` with 12 `股票` and 12 `基金`; 2 excluded `纳入标记 = N`: `P-ZZ-903`/`EQ-Z738`, `P-ZZ-880`/`FD-ZZ317`), `stock_prices.csv` (141 rows, 15 cols), and `fund_nav.xlsx` (`nav_history` 140 rows, `source_note` 3 rows).
- Ran per-product, per-interval coverage diagnostic and duplicate/null checks across all 24 included products and 3 intervals.

## Artifacts
- As of these summarized steps, no workbook generation script or output file has been created (`/workspace/output/` exists).
- Target deliverable: `/workspace/output/stock_fund_return_compare.xlsx` with sheets `aligned_returns`, `missing_date_exceptions`, `ranked_comparison`, `summary`.

## Verified checks
- Included universe verified: 24 `纳入标记 = Y` products (12 `股票` mapped to `stock_prices`, 12 `基金` mapped to `fund_nav`), 2 excluded (`P-ZZ-903`, `P-ZZ-880`), plus unmapped source distractor codes `EQ-X77R` and `FD-XN777`.
- Duplicate and null checks passed: duplicate dates occur only in excluded codes (`EQ-Z738`: 3, `FD-ZZ317`: 3); zero duplicates and zero nulls in `收盘`/`累计净值` among the 24 included products.
- Per-interval coverage verified (18 valid + 6 exceptions per interval): `P-XW-916` (`EQ-W16X`) and `P-YA-890` (`FD-GL526`) are `source_code_not_found` in all 3 intervals; `I-2026-05-early` has 4 later-only products (`P-DM-011`, `P-GL-063`, `P-QD-574`, `P-NC-337` → `missing_end_observation`); `I-2026-05-late` has 4 both-sides products (`P-CT-028`, `P-PV-481`, `P-MN-331`, `P-EP-044` → `no_usable_observation_in_interval`); `I-2026-06-window` has 4 earlier-only products (`P-RY-618`, `P-UM-763`, `P-KR-115`, `P-FR-087` → `missing_start_observation`).

## Open discrepancies
- As of these summarized steps, `/workspace/output/stock_fund_return_compare.xlsx` has not yet been generated or checked for detail-to-summary reconciliation (subsequent steps below supersede this state).

## Active constraints
- Offline only (static files in `/workspace/input/` only; no network, live quotes, trading, or external interfaces); no forecasts, recommendations, or investment advice.
- Include only `纳入标记 = Y` products; use `收盘` for stocks and `累计净值` for funds (never `单位净值` or compounded `日增长率`); start = first in-window observation on/after start, end = last in-window observation on/before end; no zero-fill, extrapolation, or cross-interval data.
- Follow `interval_config.json` `exception_assignment_policy` verbatim; round returns to 6 decimals; rank within each `interval_id` by `interval_return` desc then `产品ID` asc.
- Output 4 sheets in exact order with exact required columns; `summary` emits 3 rows per interval (`股票`, `基金`, `all`) reconciling counts, averages, top product, and exception breakdowns with the detail sheets.""",

    "stock_finished": """## Progress
- Inspected all 4 static inputs in `/workspace/input/`: `interval_config.json`, `product_map.xlsx` (sheet `产品清单`, 26 rows), `stock_prices.csv` (141 data rows, UTF-8 BOM, 15 cols), `fund_nav.xlsx` (`nav_history` 140 rows, `source_note` 3 rows).
- Confirmed `pandas` 3.1.1 and `openpyxl` 3.1.5, 24 included products (`纳入标记 = Y`: 12 `股票`, 12 `基金`), 2 excluded (`P-ZZ-903`/`EQ-Z738`, `P-ZZ-880`/`FD-ZZ317`), and 3 config intervals (`I-2026-05-early`, `I-2026-05-late`, `I-2026-06-window`).
- Diagnosed per-product, per-interval record availability across all 24 included products (18 valid returns and 6 exceptions per interval; 9 valid / 3 exceptions per asset type).
- Wrote `/tmp/build_workbook.py` implementing alignment, verbatim `exception_assignment_policy` classification, within-interval ranking (`interval_return` desc, `产品ID` asc), and `summary` aggregation (`股票`/`基金`/`all`).

## Artifacts
- `/tmp/build_workbook.py` — workbook generation script written in step 6 (executed and validated in subsequent steps below).
- As of these summarized steps, `/workspace/output/stock_fund_return_compare.xlsx` has not yet been generated by `/tmp/build_workbook.py` (created and verified in subsequent steps below).

## Verified checks
- Input schemas, row counts, and date spans verified: `stock_prices.csv` 141 rows (2026-05-06..2026-06-12), `fund_nav.xlsx` `nav_history` 140 rows (2026-05-06..2026-06-12), `source_note` confirms `累计净值` as return basis.
- Included filter `纳入标记 = Y` verified: 24 products (12 `股票`, 12 `基金`); duplicate dates appear only in excluded codes (`EQ-Z738`, `FD-ZZ317`); unmapped distractor codes (`EQ-X77R`, `FD-XN777`) confirmed outside `product_map.xlsx`.
- Per-interval exception mapping verified against verbatim `interval_config.json` policy: `P-XW-916` (`EQ-W16X`) and `P-YA-890` (`FD-GL526`) → `source_code_not_found` in all 3 intervals; `I-2026-05-early` 4 later-only → `missing_end_observation` (`P-DM-011`, `P-GL-063`, `P-QD-574`, `P-NC-337`); `I-2026-05-late` 4 both-sides → `no_usable_observation_in_interval` (`P-CT-028`, `P-PV-481`, `P-MN-331`, `P-EP-044`); `I-2026-06-window` 4 earlier-only → `missing_start_observation` (`P-RY-618`, `P-UM-763`, `P-KR-115`, `P-FR-087`).
- In-window observation counts verified >= 3 for all 54 valid product-interval pairs (no single-observation degenerate cases).

## Open discrepancies
- None. (All input data, policy mappings, and edge cases are resolved as of steps 1..6; workbook generation and validation follow in subsequent steps below.)

## Active constraints
- Offline only (static files in `/workspace/input/` only; no network, live quotes, trading, or external interfaces); no forecasts, recommendations, or investment advice.
- Output `/workspace/output/stock_fund_return_compare.xlsx` with 4 sheets in exact order (`aligned_returns`, `missing_date_exceptions`, `ranked_comparison`, `summary`) and exact required column names/order.
- Only `纳入标记 = Y` products; stock field `收盘`, fund field `累计净值`; formula `end_value / start_value - 1` rounded to 6 decimals; no zero-fill, extrapolation, or cross-interval data; blank `first_available_date_in_window`/`last_available_date_in_window` for zero-in-window exceptions.
- Rank within each `interval_id` by `interval_return` desc then `产品ID` asc; `summary` outputs 3 rows per interval (`股票`, `基金`, `all`) reconciling with the three detail sheets.""",
}


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def parse_summary_sections(summary: str) -> dict[str, list[str]]:
    """Parse an ``office-task-state-v2`` markdown summary into section -> bullets."""
    sections: dict[str, list[str]] = {}
    section_order: list[str] = []
    current: str | None = None
    for raw_line in summary.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            current = line
            if current in sections:
                raise ValueError(f"Duplicate summary section: {current}")
            sections[current] = []
            section_order.append(current)
        elif line.startswith("- "):
            if current is None:
                raise ValueError("Bullet appeared before any section heading")
            sections[current].append(line[2:].strip())
        else:
            raise ValueError(f"Unexpected non-heading, non-bullet line: {line!r}")
    if tuple(section_order) != REQUIRED_SECTIONS:
        raise ValueError(
            f"Section headings/order mismatch: got {tuple(section_order)}, "
            f"expected {REQUIRED_SECTIONS}"
        )
    return sections


def validate_task_state_v2_summary(
    summary: str,
    *,
    expect_none_discrepancies: bool = False,
) -> dict[str, Any]:
    """Validate structural invariants of an ``office-task-state-v2`` handoff."""
    sections = parse_summary_sections(summary)
    total_bullets = sum(len(items) for items in sections.values())
    if total_bullets > 25:
        raise ValueError(f"Summary exceeds 25-bullet budget: {total_bullets}")
    for heading, items in sections.items():
        if not items:
            raise ValueError(f"Empty section without '- None.': {heading}")
    lowered = summary.lower()
    for phrase in FORBIDDEN_UNSCOPED_NEGATIVES:
        if phrase in lowered:
            raise ValueError(f"Unscoped global negative phrase found: {phrase!r}")
    if expect_none_discrepancies:
        discrepancies = sections["## Open discrepancies"]
        if len(discrepancies) != 1 or not re.match(r"^None\b", discrepancies[0]):
            raise ValueError(
                f"Finished snapshot summary must state None under Open discrepancies, "
                f"got: {discrepancies!r}"
            )
    return {
        "section_counts": {k: len(v) for k, v in sections.items()},
        "total_bullets": total_bullets,
        "chars": len(summary),
    }


def load_snapshot(
    snapshot: SnapshotSpec,
    *,
    manifest_by_name: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load exact prefix actor_steps and strict tools schema for a snapshot."""
    trials = sorted(snapshot.source_dir.glob(f"*{snapshot.task}"))
    if len(trials) != 1:
        raise ValueError(
            f"Expected 1 trial dir for {snapshot.name} in {snapshot.source_dir}, found {len(trials)}"
        )
    trial = trials[0]
    traj_path = trial / "trial-trajectory.jsonl"
    steps: list[dict[str, Any]] = []
    source_line = 0
    with traj_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            event = json.loads(line)
            if event.get("event") == "actor_step":
                steps.append(event)
                if len(steps) == snapshot.call:
                    source_line = line_number
                    break
    if len(steps) != snapshot.call:
        raise ValueError(
            f"Missing prefix for {snapshot.name}: got {len(steps)} steps, expected {snapshot.call}"
        )
    tools = json.loads((trial / "tools-schema.json").read_text(encoding="utf-8"))["tools"]
    messages = steps[-1]["original_messages"]
    spans = completed_tool_turns(messages)
    record = {
        "snapshot": snapshot.name,
        "source": str(traj_path.relative_to(RUNS_DIR)),
        "source_line": source_line,
        "request_call": snapshot.call,
        "total_completed_turns": len(spans),
        "expected_covered_turns": snapshot.expected_covered_turns,
        "expected": snapshot.expected,
        "evidence": snapshot.evidence,
        "messages_sha256": sha256_json(messages),
        "tools_sha256": sha256_json(tools),
    }
    if manifest_by_name and snapshot.name in manifest_by_name:
        ref = manifest_by_name[snapshot.name]
        for key in ("messages_sha256", "tools_sha256", "source_line", "request_call"):
            if record[key] != ref[key]:
                raise ValueError(
                    f"Manifest mismatch for {snapshot.name}.{key}: "
                    f"{record[key]!r} != {ref[key]!r}"
                )
    return steps, tools, record


class FixedBoundarySummarizer:
    """Deterministic summarizer injecting a hand-verified summary at the final boundary."""

    prompt_version = PROMPT_VERSION
    model = "hand-verified"
    disable_thinking = True

    def __init__(self, final_summary: str, *, expected_calls: int) -> None:
        if expected_calls < 1:
            raise ValueError("expected_calls must be >= 1")
        self.final_summary = final_summary
        self.expected_calls = expected_calls
        self.call_count = 0

    def summarize(self, conversation: str) -> dict[str, Any]:
        self.call_count += 1
        if self.call_count == self.expected_calls:
            text = self.final_summary
        else:
            # Distinct intermediate placeholder so OfficeCoMemCore never rejects as unchanged.
            text = (
                f"## Progress\n- Intermediate boundary placeholder #{self.call_count}.\n\n"
                "## Artifacts\n- None.\n\n"
                "## Verified checks\n- None.\n\n"
                "## Open discrepancies\n- None.\n\n"
                "## Active constraints\n- None."
            )
        return {
            "summary": text,
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0,
        }


def project_with_hand_summary(
    snapshot: SnapshotSpec,
    steps: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    hand_summary: str,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Run OfficeCoMemCore.observe + project_request and verify projection invariants."""
    if snapshot.expected_covered_turns % STEP_K != 0:
        raise ValueError(
            f"expected_covered_turns ({snapshot.expected_covered_turns}) not multiple of {STEP_K}"
        )
    expected_calls = snapshot.expected_covered_turns // STEP_K
    summarizer = FixedBoundarySummarizer(hand_summary, expected_calls=expected_calls)
    core = OfficeCoMemCore(
        task=TaskSpec("workbuddy-office", "1.0", snapshot.task, ""),
        summarizer=summarizer,
        step_k=STEP_K,
        per_result_char_cap=PER_RESULT_CHAR_CAP,
        max_input_chars=MAX_INPUT_CHARS,
        include_covered_steps=True,
    )
    identity = TrialIdentity("office-closure-control", snapshot.task, snapshot.name, snapshot.name)
    for index, step in enumerate(steps, 1):
        if step.get("duplicate") is True:
            continue
        messages = step["original_messages"]
        core.observe(
            identity,
            {"messages": messages},
            request_hash=sha256_json(messages),
            sequence=step.get("sequence") or index,
            previous_context=core._render_context(),
        )
    if core.covered_turns != snapshot.expected_covered_turns:
        raise RuntimeError(
            f"Unexpected covered_turns for {snapshot.name}: "
            f"got {core.covered_turns}, expected {snapshot.expected_covered_turns}"
        )
    if core.summary != hand_summary:
        raise RuntimeError(f"Final summary mismatch in OfficeCoMemCore for {snapshot.name}")

    original_messages = steps[-1]["original_messages"]
    projected_messages = core.project_request({"messages": original_messages})["messages"]

    # Verify structural projection invariants.
    spans = completed_tool_turns(original_messages)
    first_turn_start = spans[0][0]
    if projected_messages[:first_turn_start] != original_messages[:first_turn_start]:
        raise RuntimeError(f"Static prefix modified during projection for {snapshot.name}")
    summary_msg = projected_messages[first_turn_start]
    expected_tag = f'<summary covered_steps="1..{core.covered_turns}">'
    if summary_msg.get("role") != "user" or not str(summary_msg.get("content", "")).startswith(expected_tag):
        raise RuntimeError(f"Missing expected covered_steps summary header for {snapshot.name}")
    expected_tail = original_messages[spans[core.covered_turns][0]:]
    actual_tail = projected_messages[first_turn_start + 1:]
    if actual_tail != expected_tail:
        raise RuntimeError(f"Raw tail after summary diverged from original history for {snapshot.name}")

    # Cross-check against observed G4 projected raw tail when available.
    observed_projected = steps[-1].get("projected_messages") or []
    observed_tail_checked = False
    if any(str(m.get("content", "")).startswith("<summary") for m in observed_projected):
        prev_model = os.environ.get("WB_OFFICE_DEEPSEEK_MODEL")
        os.environ["WB_OFFICE_DEEPSEEK_MODEL"] = ACTOR_MODEL
        try:
            prep_new = prepare_request({"model": ROUTE, "messages": projected_messages, "tools": tools}, ROUTE)["messages"]
            prep_obs = prepare_request({"model": ROUTE, "messages": observed_projected, "tools": tools}, ROUTE)["messages"]
        finally:
            if prev_model is None:
                os.environ.pop("WB_OFFICE_DEEPSEEK_MODEL", None)
            else:
                os.environ["WB_OFFICE_DEEPSEEK_MODEL"] = prev_model
        tail_new = [m for m in prep_new if not str(m.get("content", "")).startswith("<summary")]
        tail_obs = [m for m in prep_obs if not str(m.get("content", "")).startswith("<summary")]
        if tail_new != tail_obs:
            raise RuntimeError(f"Projected raw tail mismatches observed G4 projection for {snapshot.name}")
        observed_tail_checked = True

    meta = {
        "covered_turns": core.covered_turns,
        "total_completed_turns": len(spans),
        "tail_turns": len(spans) - core.covered_turns,
        "original_message_count": len(original_messages),
        "projected_message_count": len(projected_messages),
        "observed_g4_tail_verified": observed_tail_checked,
        "summary_block_sha256": sha256_json(summary_msg["content"]),
    }
    return projected_messages, core.covered_turns, meta


def extract_tool_details(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details = []
    for call in calls:
        function = call["function"]
        raw_args = function.get("arguments", "{}")
        arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        details.append({
            "id": call.get("id"),
            "name": function["name"],
            "description": arguments.get("description"),
            "path": arguments.get("file_path") or arguments.get("path"),
            "arguments": arguments,
        })
    return details


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with _WRITE_LOCK, path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_actor_replay(
    client: OpenAICompatibleChatClient,
    *,
    snapshot: SnapshotSpec,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    covered_turns: int,
    condition: str,
    trial_label: str,
    temperature: float | None,
) -> dict[str, Any]:
    """Send a single frozen-Actor replay request and capture full response + reasoning."""
    payload = prepare_request({"model": ROUTE, "messages": messages, "tools": tools}, ROUTE)
    if temperature is not None:
        payload["temperature"] = temperature
    response = client.complete(payload)
    choice = response["choices"][0]
    message = choice["message"]
    calls = message.get("tool_calls") or []
    finish = choice.get("finish_reason")
    verdict = (
        "stop"
        if finish == "stop" and not calls
        else ("continue" if finish == "tool_calls" and calls else "invalid")
    )
    return {
        "snapshot": snapshot.name,
        "condition": condition,
        "trial_label": trial_label,
        "temperature": temperature,
        "covered_turns": covered_turns,
        "expected": snapshot.expected,
        "matched_expected": verdict == snapshot.expected,
        "verdict": verdict,
        "finish_reason": finish,
        "actor_input_sha256": sha256_json(payload["messages"]),
        "reasoning_content": message.get("reasoning_content") or message.get("reasoning"),
        "content": message.get("content"),
        "tool_calls": extract_tool_details(calls),
        "usage": response.get("usage"),
        "latency_ms": response.get("_latency_ms"),
    }


def load_previous_followup_results() -> dict[str, dict[str, Any]]:
    """Load previous full/expert/sft replay_summary.json indexed by snapshot name."""
    summary_path = FOLLOWUP_DIR / "replay_summary.json"
    if not summary_path.is_file():
        return {}
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    return {item["snapshot"]: item for item in doc.get("snapshots", [])}


def build_comparison_report(
    *,
    records: list[dict[str, Any]],
    hand_summary_entries: dict[str, dict[str, Any]],
    manifest_records: dict[str, dict[str, Any]],
    previous_by_snapshot: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble structured comparison across full / expert / sft / hand_verified."""
    by_snap: dict[str, list[dict[str, Any]]] = {s.name: [] for s in SNAPSHOTS}
    for row in records:
        if row["snapshot"] in by_snap:
            by_snap[row["snapshot"]].append(row)

    snapshot_reports = []
    for snap in SNAPSHOTS:
        rows = by_snap[snap.name]
        hand_default = [r for r in rows if r["condition"] == "hand_verified" and r["temperature"] is None]
        hand_temp0 = [r for r in rows if r["condition"] == "hand_verified" and r["temperature"] == 0]
        full_diag = [r for r in rows if r["condition"] == "full_diag"]

        prev = previous_by_snapshot.get(snap.name, {}).get("conditions", {})

        def compact_prev(cond: str) -> list[dict[str, Any]]:
            return [
                {
                    "guidance": entry["guidance"],
                    "action": entry["action"],
                    "covered_turns": entry["covered_turns"],
                    "next_tools": entry["next_tools"],
                }
                for entry in prev.get(cond, [])
            ]

        def compact_new(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "trial_label": r["trial_label"],
                    "temperature": r["temperature"],
                    "verdict": r["verdict"],
                    "matched_expected": r["matched_expected"],
                    "finish_reason": r["finish_reason"],
                    "covered_turns": r["covered_turns"],
                    "next_tools": [
                        {
                            "tool": tc["name"],
                            "description": tc.get("description"),
                            "path": tc.get("path"),
                        }
                        for tc in r.get("tool_calls", [])
                    ],
                    "reasoning_chars": len(r.get("reasoning_content") or ""),
                    "reasoning_tokens": (r.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens"),
                    "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                    "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                    "latency_ms": r.get("latency_ms"),
                }
                for r in items
            ]

        snapshot_reports.append({
            "snapshot": snap.name,
            "expected": snap.expected,
            "covered_turns": snap.expected_covered_turns,
            "evidence": snap.evidence,
            "manifest": manifest_records[snap.name],
            "hand_summary_stats": hand_summary_entries[snap.name]["validation"],
            "previous_conditions": {
                "full": compact_prev("full"),
                "expert": compact_prev("expert"),
                "sft": compact_prev("sft"),
            },
            "closure_control": {
                "hand_verified_default": compact_new(hand_default),
                "hand_verified_temp0": compact_new(hand_temp0),
                "full_diag": compact_new(full_diag),
            },
        })

    hand_rows = [r for r in records if r["condition"] == "hand_verified"]
    return {
        "actor_model": ACTOR_MODEL,
        "prompt_version": PROMPT_VERSION,
        "step_k": STEP_K,
        "include_covered_steps": True,
        "total_maas_calls_executed": len(records),
        "hand_verified_calls": len(hand_rows),
        "hand_verified_matched_expected": sum(1 for r in hand_rows if r["matched_expected"]),
        "snapshots": snapshot_reports,
        "raw_responses": records,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to store hand_summaries.json and closure_control_results.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load snapshots, validate summaries and projections, write hand_summaries.json, without calling MaaS.",
    )
    parser.add_argument(
        "--no-full-diagnostic",
        action="store_true",
        help="Skip the 2 extra full-history reasoning-capture replays on contract_finished.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Thread concurrency for MaaS replay requests.",
    )
    args = parser.parse_args(argv)

    os.environ["WB_OFFICE_DEEPSEEK_MODEL"] = ACTOR_MODEL
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = FOLLOWUP_DIR / "replay-manifest.json"
    manifest_by_name: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_by_name = {item["snapshot"]: item for item in manifest_doc.get("snapshots", [])}

    loaded: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]] = {}
    projected: dict[str, tuple[list[dict[str, Any]], int, dict[str, Any]]] = {}
    hand_summary_entries: dict[str, dict[str, Any]] = {}

    for snap in SNAPSHOTS:
        steps, tools, manifest_rec = load_snapshot(snap, manifest_by_name=manifest_by_name)
        loaded[snap.name] = (steps, tools, manifest_rec)
        hand_text = HAND_VERIFIED_SUMMARIES[snap.name]
        val_stats = validate_task_state_v2_summary(
            hand_text,
            expect_none_discrepancies=(snap.expected == "stop"),
        )
        proj_msgs, covered, proj_meta = project_with_hand_summary(snap, steps, tools, hand_text)
        projected[snap.name] = (proj_msgs, covered, proj_meta)
        prep = prepare_request({"model": ROUTE, "messages": proj_msgs, "tools": tools}, ROUTE)
        hand_summary_entries[snap.name] = {
            "snapshot": snap.name,
            "expected": snap.expected,
            "covered_turns": covered,
            "total_completed_turns": manifest_rec["total_completed_turns"],
            "summary": hand_text,
            "summary_sha256": sha256_json(hand_text),
            "validation": val_stats,
            "projection": proj_meta,
            "actor_input_sha256": sha256_json(prep["messages"]),
        }

    (output_dir / "hand_summaries.json").write_text(
        json.dumps(
            {
                "actor_model": ACTOR_MODEL,
                "prompt_version": PROMPT_VERSION,
                "step_k": STEP_K,
                "include_covered_steps": True,
                "snapshots": hand_summary_entries,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    if args.dry_run:
        print(f"Dry-run complete: validated {len(SNAPSHOTS)} snapshots and wrote {output_dir / 'hand_summaries.json'}")
        return

    # Build replay job plan.
    jobs: list[tuple[SnapshotSpec, str, str, float | None, list[dict[str, Any]], int]] = []
    for snap in SNAPSHOTS:
        proj_msgs, covered, _ = projected[snap.name]
        jobs.append((snap, "hand_verified", "default_1", None, proj_msgs, covered))
        jobs.append((snap, "hand_verified", "default_2", None, proj_msgs, covered))
        jobs.append((snap, "hand_verified", "temp0", 0.0, proj_msgs, covered))

    if not args.no_full_diagnostic:
        cf = SNAPSHOT_BY_NAME["contract_finished"]
        cf_steps, _, _ = loaded["contract_finished"]
        cf_full_msgs = cf_steps[-1]["original_messages"]
        jobs.append((cf, "full_diag", "default_1", None, cf_full_msgs, 0))
        jobs.append((cf, "full_diag", "temp0", 0.0, cf_full_msgs, 0))

    if len(jobs) > MAX_MAAS_CALLS_BUDGET:
        raise RuntimeError(
            f"Planned MaaS calls ({len(jobs)}) exceed hard budget ({MAX_MAAS_CALLS_BUDGET})"
        )

    credentials = load_credentials(REPO_ROOT / "configs/credentials.local.json")
    actor_key = resolve_credential("MAAS_API_KEY", credentials)
    actor_url = json.loads((G4_RUN / "summary.json").read_text(encoding="utf-8"))["config"]["upstream_url"]
    actor = OpenAICompatibleChatClient(url=actor_url, api_key=actor_key, model=ACTOR_MODEL)

    jsonl_path = output_dir / "actor-replays.jsonl"
    existing = load_jsonl(jsonl_path)
    done_keys = {
        (r["snapshot"], r["condition"], r["trial_label"])
        for r in existing
        if r.get("verdict") != "invalid"
    }

    pending = [
        job for job in jobs
        if (job[0].name, job[1], job[2]) not in done_keys
    ]
    print(f"Planned jobs: {len(jobs)} | already done: {len(jobs) - len(pending)} | pending: {len(pending)}", flush=True)

    errors: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        future_map = {}
        for snap, condition, trial_label, temp, msgs, covered in pending:
            _, tools, _ = loaded[snap.name]
            fut = pool.submit(
                run_actor_replay,
                actor,
                snapshot=snap,
                tools=tools,
                messages=msgs,
                covered_turns=covered,
                condition=condition,
                trial_label=trial_label,
                temperature=temp,
            )
            future_map[fut] = (snap.name, condition, trial_label)
        for fut, key in future_map.items():
            try:
                result = fut.result()
                append_jsonl(jsonl_path, result)
                tools_str = [tc["name"] + ":" + str(tc.get("description") or tc.get("path")) for tc in result["tool_calls"]]
                print(
                    f"  {result['snapshot']:20} {result['condition']:13} {result['trial_label']:9} "
                    f"verdict={result['verdict']:8} (expected={result['expected']:8}) tools={tools_str}",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"key": list(key), "error": f"{type(exc).__name__}: {exc}"})

    if errors:
        (output_dir / "replay-errors.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"{len(errors)} MaaS replay call(s) failed; see replay-errors.json")

    all_records = load_jsonl(jsonl_path)
    # Sort deterministically by job order for clean presentation.
    order_index = {(j[0].name, j[1], j[2]): idx for idx, j in enumerate(jobs)}
    valid_records = [
        r for r in all_records
        if (r["snapshot"], r["condition"], r["trial_label"]) in order_index
        and r.get("verdict") != "invalid"
    ]
    valid_records.sort(key=lambda r: order_index[(r["snapshot"], r["condition"], r["trial_label"])])

    report = build_comparison_report(
        records=valid_records,
        hand_summary_entries=hand_summary_entries,
        manifest_records={name: item[2] for name, item in loaded.items()},
        previous_by_snapshot=load_previous_followup_results(),
    )
    results_path = output_dir / "closure_control_results.json"
    results_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {results_path} ({len(valid_records)} completed replays)", flush=True)


if __name__ == "__main__":
    main()
