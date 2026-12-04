# Experiment Handoff

Archived on 2026-12-04. Paths and status below describe the original workspace.
The [current baseline handoff](../experiment-handoff.md) and
[archived configurations](../../configs/experiments/archive/abc/) are available in this copy.

Repository: `/home/zat/mem_workspace`, branch `main`, HEAD `3ae8efec9d857b6519927f25fe1ecaa71096d478`.

Current recheck correction (2026-12-02): the worktree HEAD is
`74c13b6048a34ad53f15de970433e91957d36180`; the HEAD above is the historical
handoff snapshot. The worktree contains pre-existing changes from multiple
sessions. No reset, clean, stash, checkout, or broad overwrite was performed.

The currently available corrected Office report is under
`runs/workbuddy/office-ablation-final-recovery-20261201T191659Z-fbf539c9/`.
It records 150 settled/scored Trials, 141 validated Trials, 5 official task
passes, no missing Trials, and no cleanup failures. The nine unvalidated A/B
Trials remain a limitation. The available strict single-task smoke is recorded
separately below; neither artifact proves completion of the active full-scope
Goal.

## Current Verified Status (2026-12-02)

The repository contains two distinct experiment contracts. The older
`configs/experiments/workbench-office-memory-ablation.v1.json` remains a
preflight declaration and is not the runnable Office-only contract. The
runnable Office-only contract is
`configs/experiments/workbuddy-office-ablation.v1.json`; it is `ready`, selects
all 50 official Office tasks without sampling, declares A/B/C separately, and
sets global Trial concurrency to 4.

The current offline checks verified that the shared WorkBuddy config loader
accepts both the four-suite contract and the independent Office-only contract,
while preserving their distinct suite counts and task-selection declarations.
The focused ablation/config/selection/queue/report/resume tests most recently
passed with `29 passed` after the formal scheduler was made to consume the
frozen global concurrency field. The broader middleware/Office/config suite
passed with `183 passed`. An Office-only dry-run selected 150 Trials (50 per
condition) and created only a planning sidecar; it did not start a new Trial,
API request, Docker container, Harbor job, or formal queue. No active Office
queue process was present during this check.

The dry-run sidecar is under
`runs/workbuddy-office-ablation-20261202T132257Z-f9774272/`; it is planning
evidence only and must not be reported as an evaluation result.

## Files And State

- `configs/experiments/workbench-office-memory-ablation.v1.json`: present, status `preflight_only`; declares A/B/C, WorkBench sample size 50 and Office selection `all_canonical_tasks_no_sampling` (all 50 canonical Office tasks). This is not a runnable experiment configuration yet.
- `src/mem_demo/experiment_config.py`: present; provides config loading, partial contract checks, deterministic selectors, and snapshot construction. It is not integrated into a runner and has no focused tests.
- `src/mem_demo/session_middleware.py`: shared session-scoped middleware primitives, explicit trial identity, deduplication, locking, memory-context injection and strict Memory request construction. It is wired into the Office bridge; each controller is a separate process and a second route token is rejected within one process.
- `src/mem_demo/benchmarks/workbuddy_office/strict_proxy.py`: current Office strict six-tool bridge with per-process, route-token-bound Memory state. Global formal concurrency is isolated by one bridge/controller process per Trial, while Harbor concurrency remains one inside each Trial.
- `docs/experiment-handoff.md`: this handoff.

At handoff, `git status --short` showed six pre-existing modified files: `scripts/workbench/prepare_strict_retry_run.py`, `scripts/workbuddy_office/README.md`, `src/mem_demo/benchmarks/workbuddy_office/manifest.py`, `tests/workbench/test_prepare_strict_retry_run.py`, `tests/workbuddy_office/__init__.py`, and `tests/workbuddy_office/test_adapter.py`. They were not changed here. It also showed 23 pre-existing untracked implementation/config/test files from the earlier work, including the experiment config, `experiment_config.py`, `session_middleware.py`, `strict_proxy.py` and related Office/WorkBench scripts/tests. This handoff adds one more untracked file: `docs/experiment-handoff.md`. None were staged. Do not assume authorship or stage these files without checking with the active implementation sessions. No run output was touched.

## Implemented Versus Pending

- Shared Memory middleware has focused tests for explicit identity, session handling, request deduplication, history projection and strict-schema request/response validation. A provider incompatibility probe failed closed; it is retained as a failed attempt, not a fallback path.
- Office's bridge converts CBC's six Office tool schemas to provider strict tool schemas, wires H/G through the route-bound middleware, preserves CBC tool calls/results, and rejects a second route token in one process. The formal scheduler launches independent controller processes with separate Trial roots and tokens.
- The Office A/B/C path is implemented in `hg_core.py` and `run_ablation.py`: A is H+G with dynamic JEV, B is H without G, and C is H+G with fixed K=5. The history projection replaces only committed covered complete tool turns outside the recent window; it is not summary-only append.
- WorkBench strict Actor/Memory integration remains owned by the other session and must be verified against the current `clients.py` before the four-suite config can become runnable. JEV remains on its existing Noul probability protocol as the explicit exception to strict JSON Schema.
- The run-private CBC preset path is implemented and the existing strict smoke report records `autoCompactEnabled: false` in the resolved gate/manifest path; this still does not prove the active full-scope evaluation is complete.

## Config And Parameters

The active contracts are `configs/experiments/workbuddy-office-ablation.v1.json` for the runnable Office-only scope and `configs/experiments/workbuddy-memory-ablation.v1.json` for the declared four-suite scope. A is H/G with dynamic JEV; B is H only; C is H/G with fixed-step K=5. Office uses the canonical 50-task dataset without sampling. The formal scheduler reads and enforces `max_concurrent_trials: 4`; each Trial controller still uses internal Harbor concurrency 1 for isolation. The four-suite config remains `preflight_only` until the shared WorkBench paths and all requested suite-specific runners are verified.

Keep `preflight_only` until all of the following are true: WorkBench strict Actor and shared Memory provider-schema paths are implemented and tested; API strict response compatibility is demonstrated or a recoverable per-attempt policy is operational; Office Memory routing is explicit and isolated for every trial; the requested concurrency limit is enforced and tested; A/B/C conditions are executable; run-private CBC compaction-off resolution is verified; snapshots/results are written by the actual runners; and reviewed smoke/API checks pass. Do not remove the preflight gate to make an incomplete run appear runnable.

## Session Work Items

**WorkBuddy session**

- Office strict bridge, route-bound middleware, H/G conditions, fixed-step K=5, formal global concurrency 4, source snapshots, retry policy, and scoped cleanup checks are implemented and covered by offline tests.
- Remaining Office work is real concurrency-4 smoke and any required new official run; historical Office evidence has nine A/B Trials still unvalidated after dynamic-JEV failures.
- Do not weaken strict schema, route isolation, score ownership, or cleanup gates to make those Trials appear validated.

**WorkBench session**

- Update `src/mem_demo/clients.py` and relevant config/CLI wiring for provider-enforced strict Actor schema and shared Memory JSON Schema requests; fail closed per attempt without permanent task exclusion or fallback to JSON mode.
- Add focused provider-payload and response-contract tests. Preserve JEV's existing Noul protocol.
- Connect A/B/C conditions and snapshot recording to the actual WorkBench runner only as needed for its delegated ablation.

**Shared-file coordination**

- `src/mem_demo/session_middleware.py` is the shared interface: coordinate before changing signatures or identity semantics.
- `configs/experiments/workbench-office-memory-ablation.v1.json` and this document are shared declarations; do not stage or rewrite them blindly because Git does not currently report them as untracked.
- The six pre-existing modified files listed above belong to the existing worktree state; avoid replacing their edits. In particular, avoid overlapping changes in `strict_proxy.py` unless coordinated with the Office session.

## Verification

No benchmark, Docker, Harbor or new API call was started during this handoff. Verification on `direct180`:

- Historical handoff verification recorded `43 passed` for the focused middleware/proxy/provider set. Re-running the same command in the project-local environment, with the current test collection, produced `58 passed` and one Starlette deprecation warning. The latter is the current verification result; it does not retroactively change the historical run record.
- `PYTHONPATH=src:upstream/workbuddy-bench/src .venv-office/bin/python -m py_compile src/mem_demo/experiment_config.py src/mem_demo/session_middleware.py src/mem_demo/benchmarks/workbuddy_office/strict_proxy.py` — passed.
- Config read with `load_experiment_config()` — passed; printed `preflight_only`, WorkBench sample size `50`, Office `all_canonical_tasks_no_sampling`, K `5`.
- `git diff --check` — passed.
- The historical `/tmp/workbuddy-office-venv` remains available for old-run reproduction only. New runs use the project-local `.venv-office` created by `scripts/workbuddy_office/bootstrap_env.py`.

## Project-local environment and targeted retry (2026-12-02)

The Office controller environment is now project-local at
`/home/zat/mem_workspace/.venv-office`; it is ignored by Git and can be
recreated with `scripts/workbuddy_office/bootstrap_env.py`. The old
`/tmp/workbuddy-office-venv` was retained and was not used for the new retry.
The environment fix preserves the virtualenv's logical `bin/python` path so
its site-packages are not lost through symlink resolution. `bootstrap_env.py
--check` passed and the Office environment test suite passed.

The maintained `scripts/workbuddy_office/retry_unvalidated.py` ran the nine
previously unvalidated A/B Trial identities from a fresh source snapshot with
global concurrency 4. All nine reached Harbor, produced an official score,
passed strict tool-schema audit, and completed owned Docker cleanup. All nine
still failed the H/G validation gate at dynamic JEV (`compress_h`,
`RuntimeError`, three bounded application attempts), so they remain scored but
unvalidated. No old result was overwritten.

The current corrected sidecars are:

- `runs/workbuddy/office-ablation-final-recovery-20261201T191659Z-fbf539c9/official-paired-report-corrected-20261202T115925Z.json`
- `runs/workbuddy/office-ablation-final-recovery-20261201T191659Z-fbf539c9/completion-summary-corrected-20261202T115925Z.json`

They contain 150 expected/settled/scored Office Trials and 100 A-vs-B/C pairs;
validation remains 141/150: A 44/50, B 47/50, C 50/50. The nine A/B Trials
remain scored but unvalidated after bounded dynamic-JEV failures. These are
historical Office evidence, not completion of the active full WorkBuddy scope.

A real strict single-task Office smoke and a model-free lifecycle smoke are
recorded below. No new formal evaluation queue is active. The mounted
`.venv-workbench/bin/python` is a remote Linux executable and cannot run on the
local macOS host (`exec format error`).

## Office Dynamic JEV Recovery (2026-12-01)

The initial official Office C run completed 50/50 validated Trials. The A/B run
completed all 100 official Trials and retained official scores and owned cleanup,
but only 9/100 passed the H/G validation gate. Trial audits show fail-closed
`MemoryCoreError` after `OfficeHGCore` reported an unavailable dynamic JEV decision;
fixed-step C does not call JEV. Do not report the A/B scores as validated memory
results.

The frozen Office recovery policy is at most 3 JEV application attempts per
decision, with 0.25-second exponential initial backoff (0.25s, then 0.5s), one HTTP
attempt per application attempt, and no retry on `CallBudgetExhausted`. Invalid
JEV responses and transport/runtime errors still fail closed after exhaustion.
The source records retry counts and final JEV failure types. Validate this policy
with a real A/B official task smoke before starting any full recovery queue.
