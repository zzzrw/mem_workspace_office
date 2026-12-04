from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from trace_viewer.loader import RunLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH = REPO_ROOT / "runs/memory-batch1-20261119"


class BatchLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loader = RunLoader(BATCH)
        cls.index = cls.loader.run_index()

    def test_current_batch_discovers_all_tasks(self) -> None:
        self.assertEqual(self.index["task_count"], 30)
        self.assertEqual(self.index["status_counts"], {"completed": 21, "error": 9})
        self.assertEqual(self.index["activity"], {"memory_task_count": 0, "jev_task_count": 0})

    def test_domain_filtered_initial_tables(self) -> None:
        detail = self.loader.task_detail("task-002")
        self.assertEqual(
            [table["table_key"] for table in detail["initial_tables"]],
            ["customer_relationship_manager_data.csv", "calendar_events.csv"],
        )
        self.assertEqual(detail["initial"]["task"]["task_id"], "multi_domain_tasks_and_outcomes:0:653886ede5e3")

    def test_actor_protocol_failure_preserves_diagnostic_source(self) -> None:
        detail = self.loader.task_detail("task-002")
        self.assertEqual(detail["status"], "error")
        self.assertEqual(len(detail["steps"]), 1)
        error = detail["steps"][0]["runtime_errors"][0]
        self.assertEqual(error["diagnostic"]["code"], "invalid_dsml_action")
        self.assertEqual(error["_source_line"], 3)
        self.assertIn("Let me analyze the task", error["diagnostic"]["assistant_text"])

    def test_dsml_suffix_failure_keeps_second_step(self) -> None:
        detail = self.loader.task_detail("task-003")
        self.assertEqual(len(detail["steps"]), 2)
        error = detail["steps"][1]["runtime_errors"][0]
        self.assertIn("</｜｜DSML｜｜ parameter>", error["diagnostic"]["assistant_text"])

    def test_current_batch_does_not_invent_memory_or_jev_activity(self) -> None:
        detail = self.loader.task_detail("task-027")
        self.assertFalse(detail["has_memory_activity"])
        self.assertFalse(detail["has_jev_activity"])
        self.assertTrue(all(not step["has_memory_activity"] for step in detail["steps"]))
        self.assertTrue(all(not step["has_jev_activity"] for step in detail["steps"]))

    def test_new_batch_private_evaluation_is_loaded_separately(self) -> None:
        detail = self.loader.task_detail("task-000")
        self.assertEqual(detail["private_evaluation"]["case_id"], "task-000")
        self.assertTrue(detail["private_evaluation"]["evaluation"]["success"])
        self.assertEqual(detail["evaluation"]["metrics"]["official_correct"], True)


class NewTraceMemoryAndJevTests(unittest.TestCase):
    def test_legacy_case_layout_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "case-0000").mkdir()
            (root / "manifest.json").write_text(json.dumps({"config": {}, "tasks": []}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "public/task-" ):
                RunLoader(root)

    def test_memory_and_jev_inputs_outputs_are_grouped_by_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "public" / "task-000").mkdir(parents=True)
            (root / "restricted" / "task-000" / "api").mkdir(parents=True)
            task = {
                "task_id": "fixture:0:abc",
                "instruction": "Delete the latest email from Nadia",
                "public_context": {"current_time": "2023-11-30T00:00:00"},
            }
            (root / "public" / "task-000" / "task.json").write_text(json.dumps(task), encoding="utf-8")
            rows = [
                {"sequence": 0, "type": "event", "event": {"type": "INITIAL_OBSERVATION", "step": 0, "payload": {"messages": [{"role": "environment", "content": "Task started"}]}}},
                {"sequence": 1, "type": "actor_input", "step": 0, "task": task, "observation": {"messages": [{"role": "environment", "content": "Task started"}], "action_space": []}, "memory": {"h": "", "g": ""}, "recent": []},
                {"sequence": 2, "type": "event", "event": {"type": "ACTION", "payload": {"step": 0, "action": {"kind": "tool_call", "name": "email.search_emails", "arguments": {"query": "nadia"}}}}},
                {"sequence": 3, "type": "event", "event": {"type": "STEP_RESULT", "payload": {"step": 0, "messages": [{"role": "environment", "content": "found"}], "error": None, "terminated": False, "truncated": False}}},
                {"sequence": 4, "type": "compression_check_input", "step": 0, "task": task, "observation": {"messages": []}},
                {"sequence": 5, "type": "compression_decision", "step": 0, "policy": "jev", "compress": True, "threshold": 0.5, "probability": 0.7, "reason": "jev_yes"},
                {"sequence": 6, "type": "memory_input", "step": 0, "task": task, "memory": {"h": "", "g": ""}, "events": []},
                {"sequence": 7, "type": "memory_candidate", "step": 0, "candidate": {"h": "found email", "g": "delete it", "evidence_ids": ["evt_00003"]}, "valid": True, "reason": "ok"},
                {"sequence": 8, "type": "jev_input", "step": 0, "task": task, "candidate_g": "delete it", "events": []},
                {"sequence": 9, "type": "jev_result", "step": 0, "result": {"model": "jev", "answers": {"supported_completion": {"type": "noul", "noul": 0.9}}}},
            ]
            trace_path = root / "restricted" / "task-000" / "trace.jsonl"
            trace_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"config": {}, "tasks": []}), encoding="utf-8")

            detail = RunLoader(root).task_detail("task-000")

        self.assertTrue(detail["has_memory_activity"])
        self.assertTrue(detail["has_jev_activity"])
        first = detail["steps"][0]
        self.assertEqual(len(first["memory_inputs"]), 1)
        self.assertEqual(len(first["memory_candidates"]), 1)
        self.assertEqual(len(first["compression_decisions"]), 1)
        self.assertEqual(len(first["jev_inputs"]), 1)
        self.assertEqual(len(first["jev_results"]), 1)
        candidate = first["memory_candidates"][0]["candidate"]
        self.assertIn("h", candidate)
        self.assertIn("g", candidate)
        self.assertIn("evidence_ids", candidate)
        self.assertIn("noul", first["jev_results"][0]["result"]["answers"]["supported_completion"])

    def test_split_hg_boundaries_consumption_and_api_roles_are_grouped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / "public" / "task-000"
            restricted = root / "restricted" / "task-000"
            api_dir = restricted / "api"
            public.mkdir(parents=True)
            api_dir.mkdir(parents=True)
            task = {
                "task_id": "fixture:0:split",
                "instruction": "Search email then delete the matching message",
                "public_context": {"current_time": "2023-11-30T00:00:00"},
            }
            (public / "task.json").write_text(json.dumps(task), encoding="utf-8")
            rows = [
                {"sequence": 0, "type": "actor_input", "step": 0, "task": task,
                 "observation": {"messages": [], "action_space": []},
                 "memory": {"h": "", "g": ""}, "recent": []},
                {"sequence": 1, "type": "event", "event": {"type": "ACTION", "payload": {
                    "step": 0, "action": {"kind": "tool_call", "name": "email.search_emails", "arguments": {}}}}},
                {"sequence": 2, "type": "event", "event": {"type": "STEP_RESULT", "payload": {
                    "step": 0, "messages": [{"role": "environment", "content": "one email found"}],
                    "error": None, "terminated": False, "truncated": False}}},
                {"sequence": 3, "type": "compression_check_input", "step": 0,
                 "role": "compress_h", "store": "h", "task": task,
                 "observation": {"messages": []}, "memory": {"h": "", "g": ""}, "pending": []},
                {"sequence": 4, "type": "compression_decision", "step": 0,
                 "role": "compress_h", "store": "h", "policy": "jev",
                 "compress": True, "probability": 0.7, "threshold": 0.5, "reason": "jev_yes",
                 "pending_steps": 1, "covered_through_event_id": "evt_00002"},
                {"sequence": 5, "type": "memory_input", "step": 0, "role": "compress_h",
                 "input": {"task": task, "H": "", "G": "", "events": [], "pending": [],
                           "diagnostics": {"trigger": "jev_yes"}},
                 "H": "", "G": "", "events": [], "pending": [], "diagnostics": {"trigger": "jev_yes"}},
                {"sequence": 6, "type": "memory_candidate", "step": 0, "role": "compress_h",
                 "candidate": {"schema_version": 2, "role": "compress_h", "raw_output": "{}",
                               "actions": [{"op": "WRITE_H", "value": "one email found",
                                            "evidence_ids": ["evt_00002"], "confidence": 0.9}]},
                 "valid": True, "reason": "ok", "keep_kind": None,
                 "commit": {"outcome": "write", "keep_kind": None, "event_id": "evt_00003"}},
                {"sequence": 7, "type": "compression_check_input", "step": 0,
                 "role": "compress_g", "store": "g", "task": task,
                 "observation": {"messages": []},
                 "memory": {"h": "one email found", "g": ""}, "pending": []},
                {"sequence": 8, "type": "compression_decision", "step": 0,
                 "role": "compress_g", "store": "g", "policy": "jev",
                 "compress": True, "probability": 0.8, "threshold": 0.5, "reason": "jev_yes",
                 "pending_steps": 1, "covered_through_event_id": "evt_00002"},
                {"sequence": 9, "type": "memory_input", "step": 0, "role": "compress_g",
                 "input": {"task": task, "H": "one email found", "G": "", "events": [], "pending": [],
                           "diagnostics": {"trigger": "jev_yes"}},
                 "H": "one email found", "G": "", "events": [], "pending": [],
                 "diagnostics": {"trigger": "jev_yes"}},
                {"sequence": 10, "type": "memory_candidate", "step": 0, "role": "compress_g",
                 "candidate": {"schema_version": 2, "role": "compress_g", "raw_output": "{}",
                               "actions": [{"op": "WRITE_G", "value": "delete the message",
                                            "evidence_ids": ["evt_00002"], "confidence": 0.8}]},
                 "valid": True, "reason": "ok", "keep_kind": None,
                 "commit": {"outcome": "write", "keep_kind": None, "event_id": "evt_00004"}},
                {"sequence": 11, "type": "memory_boundary", "step": 0,
                 "h_trigger": "jev_yes", "g_trigger": "jev_yes",
                 "h_outcome": "write", "g_outcome": "write",
                 "h_coverage_advanced": True, "g_coverage_advanced": True,
                 "h_pending_steps": 0, "g_pending_steps": 0,
                 "h_covered_event_id": "evt_00002", "g_covered_event_id": "evt_00002"},
                {"sequence": 12, "type": "jev_input", "step": 0, "role": "compress_g",
                 "candidate_g": "delete the message", "events": []},
                {"sequence": 13, "type": "jev_result", "step": 0, "role": "compress_g",
                 "result": {"model": "jev", "answers": {"supported_completion": {"noul": 0.9}}}},
                {"sequence": 14, "type": "actor_input", "step": 1, "task": task,
                 "observation": {"messages": [], "action_space": []},
                 "memory": {"h": "one email found", "g": "delete the message"}, "recent": []},
                {"sequence": 15, "type": "memory_consumption", "step": 1,
                 "sample_id": "fixture:0:compress_h", "role": "compress_h", "consumed": True,
                 "pending_steps": 0, "actor_memory": {"h": "one email found", "g": "delete the message"}},
                {"sequence": 16, "type": "memory_consumption", "step": 1,
                 "sample_id": "fixture:0:compress_g", "role": "compress_g", "consumed": True,
                 "pending_steps": 0, "actor_memory": {"h": "one email found", "g": "delete the message"}},
            ]
            (restricted / "trace.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            for call_id, role, context in [
                ("000001-memory", "memory", {"step": 0, "purpose": "memory_input", "memory_call_role": "compress_h"}),
                ("000002-memory", "memory", {"step": 0, "purpose": "memory_input", "memory_call_role": "compress_g"}),
                ("000003-jev", "jev", {"step": 0, "purpose": "jev_input", "jev_operation": "score_goal"}),
            ]:
                (api_dir / f"{call_id}.json").write_text(json.dumps({
                    "call_id": call_id, "role": role, **context, "step": 0,
                    "parsed_result": {"status": "ok", "stage": "test"},
                }), encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"config": {}, "tasks": []}), encoding="utf-8")

            detail = RunLoader(root).task_detail("task-000")

        boundary_step = detail["steps"][0]
        consumption_step = detail["steps"][1]
        self.assertEqual([row["role"] for row in boundary_step["memory_inputs"]],
                         ["compress_h", "compress_g"])
        self.assertEqual(
            [(row["role"], row["store"]) for row in boundary_step["compression_inputs"]],
            [("compress_h", "h"), ("compress_g", "g")])
        self.assertEqual(
            [(row["role"], row["compress"]) for row in boundary_step["compression_decisions"]],
            [("compress_h", True), ("compress_g", True)])
        self.assertEqual(boundary_step["memory_boundaries"][0]["h_outcome"], "write")
        self.assertTrue(boundary_step["memory_boundaries"][0]["h_coverage_advanced"])
        self.assertTrue(boundary_step["memory_boundaries"][0]["g_coverage_advanced"])
        self.assertEqual([row["memory_call_role"] for row in boundary_step["memory_calls"]],
                         ["compress_h", "compress_g"])
        self.assertEqual(boundary_step["jev_calls"][0]["jev_operation"], "score_goal")
        self.assertEqual([row["role"] for row in consumption_step["memory_consumptions"]],
                         ["compress_h", "compress_g"])
        self.assertEqual(consumption_step["actor_input"]["memory"]["g"], "delete the message")

    def test_one_role_only_boundary_keeps_other_role_as_not_called(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / "public" / "task-000"
            restricted = root / "restricted" / "task-000"
            public.mkdir(parents=True)
            restricted.mkdir(parents=True)
            task = {"task_id": "fixture:0:one-role", "instruction": "Do one step",
                    "public_context": {}}
            (public / "task.json").write_text(json.dumps(task), encoding="utf-8")
            rows = [
                {"sequence": 0, "type": "actor_input", "step": 0, "task": task,
                 "observation": {"messages": [], "action_space": []},
                 "memory": {"h": "", "g": ""}, "recent": []},
                {"sequence": 1, "type": "event", "event": {"type": "STEP_RESULT", "payload": {
                    "step": 0, "messages": [{"role": "environment", "content": "ok"}],
                    "error": None, "terminated": False, "truncated": False}}},
                {"sequence": 2, "type": "memory_input", "step": 0, "role": "compress_h",
                 "input": {"task": task, "H": "", "G": "", "events": [], "pending": [],
                           "diagnostics": {"trigger": "jev_yes", "pending_steps": 1}}},
                {"sequence": 3, "type": "memory_candidate", "step": 0, "role": "compress_h",
                 "candidate": {"schema_version": 2, "role": "compress_h",
                               "actions": [], "raw_output": "{\"actions\":[]}"},
                 "valid": True, "reason": "ok", "keep_kind": "keep_valid",
                 "commit": {"outcome": "keep", "keep_kind": "keep_valid"}},
                {"sequence": 4, "type": "memory_boundary", "step": 0,
                 "h_trigger": "jev_yes", "g_trigger": "jev_wait",
                 "h_outcome": "keep", "g_outcome": "not_called",
                 "h_coverage_advanced": True, "g_coverage_advanced": False,
                 "h_pending_steps": 0, "g_pending_steps": 1,
                 "h_covered_event_id": "evt_00001", "g_covered_event_id": None},
            ]
            (restricted / "trace.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            (root / "manifest.json").write_text(
                json.dumps({"config": {}, "tasks": [], "gate_mode": "independent_h_g"}),
                encoding="utf-8")

            detail = RunLoader(root).task_detail("task-000")

        boundary = detail["steps"][0]["memory_boundaries"][0]
        self.assertEqual((boundary["h_trigger"], boundary["h_outcome"]), ("jev_yes", "keep"))
        self.assertEqual((boundary["g_trigger"], boundary["g_outcome"]), ("jev_wait", "not_called"))
        self.assertTrue(boundary["h_coverage_advanced"])
        self.assertFalse(boundary["g_coverage_advanced"])
        self.assertEqual([row["role"] for row in detail["steps"][0]["memory_inputs"]], ["compress_h"])


class UnifiedStorageLoaderTests(unittest.TestCase):
    def _write_call(self, path: Path, *, role: str, purpose: str, step: int,
                    request: dict, parsed: dict, commit: dict | None = None,
                    state: str = "done", tokens: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "seq": int(path.name.split("-", 1)[0]),
            "state": state,
            "step": step,
            "role": role,
            "purpose": purpose,
            "started_at": "2026-11-21T00:00:00+00:00",
            "finished_at": "2026-11-21T00:00:01+00:00" if state == "done" else None,
            "latency_seconds": 1.0 if state == "done" else None,
            "request": request,
            "response": {"http_status": 200, "raw": json.dumps(parsed), "truncated": False} if state == "done" else None,
            "tokens": tokens or {"in": 10, "out": 2},
            "parsed": parsed,
            "commit": commit,
        }, ensure_ascii=False), encoding="utf-8")

    def _fixture(self, root: Path) -> None:
        (root / "tasks" / "task-000" / "attempt-1" / "step-00").mkdir(parents=True)
        (root / "tasks" / "task-000" / "attempt-1" / "step-01").mkdir(parents=True)
        (root / "tasks" / "task-000" / "attempt-2" / "step-00").mkdir(parents=True)
        (root / "evaluation").mkdir()
        task = {
            "case_id": "task-000",
            "task_id": "fixture:0:unified",
            "instruction": "Delete the latest email from Nadia",
            "public_context": {"current_time": "2023-11-30T00:00:00"},
            "domains": ["email"],
            "scenario": "single_domain",
            "source_domain": "email",
            "intent_operations": ["query", "modify"],
        }
        (root / "config.json").write_text(json.dumps({
            "benchmark": "workbench",
            "actor": {"model": "actor-test"},
            "memory": {"model": "memory-test"},
            "jev": {"model": "jev-test"},
            "run": {"method": "hg", "max_steps": 20, "compression_policy": "jev"},
        }), encoding="utf-8")
        (root / "tasks.json").write_text(json.dumps([task]), encoding="utf-8")
        (root / "tasks" / "task-000" / "task.json").write_text(json.dumps(task), encoding="utf-8")

        actor_input = {
            "task": task,
            "observation": {"messages": [{"role": "environment", "content": "Task started"}], "action_space": [{"name": "email.search_emails"}]},
            "memory": {"h": "", "g": ""},
            "recent": [],
        }
        request_body = {
            "model": "actor-test",
            "input": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": json.dumps(actor_input)},
            ],
        }
        step0 = root / "tasks" / "task-000" / "attempt-1" / "step-00"
        self._write_call(
            step0 / "00001-actor.json", role="actor", purpose="actor",
            step=0, request={"path": "/responses", "body": request_body},
            parsed={"status": "ok", "value": {"kind": "tool_call", "name": "email.search_emails", "arguments": {"query": "nadia"}}},
            commit={"action": {"kind": "tool_call", "name": "email.search_emails", "arguments": {"query": "nadia"}}, "step": 0},
        )
        gate_state = {
            "store": "h",
            "task": task,
            "observation": [{"role": "environment", "content": "found one email"}],
            "memory": {"h": "", "g": ""},
            "pending": [{"action": {"kind": "tool_call", "name": "email.search_emails"}, "result": [{"role": "environment", "content": "found one email"}], "event_ids": ["evt_00002", "evt_00003"]}],
            "diagnostics": {"pending_steps": 1, "pending_chars": 100, "covered_through_event_id": "evt_00003"},
        }
        self._write_call(
            step0 / "00002-gate-h.json", role="jev", purpose="gate-h",
            step=0, request={"path": "/v1/systemone", "body": {"state": gate_state, "questions": {}}},
            parsed={"status": "ok", "value": {"answers": {"should_refresh_h": {"noul": .8}}}},
        )
        memory_input = {
            "task": task, "H": "", "G": "",
            "events": [{"event_id": "evt_00002"}, {"event_id": "evt_00003"}],
            "pending": gate_state["pending"],
            "diagnostics": gate_state["diagnostics"],
        }
        memory_body = {
            "model": "memory-test",
            "input": [
                {"role": "system", "content": "memory system"},
                {"role": "user", "content": json.dumps(memory_input)},
            ],
        }
        memory_value = {"schema_version": 2, "role": "compress_h", "actions": [{"op": "WRITE_H", "value": "one email found", "evidence_ids": ["evt_00003"], "confidence": .9}]}
        self._write_call(
            step0 / "00003-memory-h.json", role="memory", purpose="memory-h",
            step=0, request={"path": "/responses", "body": memory_body},
            parsed={"status": "ok", "value": memory_value},
            commit={"outcome": "write", "valid": True, "consumed": True, "coverage_advanced": True},
        )
        self._write_call(
            step0 / "00003-memory-h.repair-1.json", role="memory", purpose="memory-h",
            step=0, request={"path": "/responses", "body": memory_body},
            parsed={"status": "ok", "value": memory_value},
            commit={"outcome": "write", "valid": True, "consumed": False, "coverage_advanced": False, "repaired": True},
            tokens={"in": 11, "out": 3},
        )

        g_ledger = {"predicates": [{
            "id": "delete_nadia_email", "statement": "latest email from Nadia is deleted",
            "status": "unverified", "detail": "search found a candidate but deletion is not verified",
            "evidence_ids": ["evt_00003"],
        }]}
        rendered_g = "UNRESOLVED\n- Unverified — latest email from Nadia is deleted. search found a candidate but deletion is not verified. (evt_00003)\n\nDONE\n- None."
        memory_input_g = {
            "task": task, "G": "", "H": "one email found",
            "previous_g_ledger": None, "previous_g_rendered": "",
            "bootstrap_from_text": False,
            "events": [{"event_id": "evt_00002"}, {"event_id": "evt_00003"}],
            "pending": gate_state["pending"],
            "diagnostics": gate_state["diagnostics"],
            "budget": {"max_chars": 900, "target_chars": 760},
        }
        memory_body_g = {
            "model": "memory-test",
            "input": [
                {"role": "system", "content": "COMPRESS_G ledger"},
                {"role": "user", "content": json.dumps(memory_input_g)},
            ],
        }
        memory_value_g = {"schema_version": 2, "role": "compress_g", "actions": [{
            "op": "WRITE_G", "value": g_ledger, "evidence_ids": ["evt_00003"], "confidence": .8,
        }], "raw_output": json.dumps({"actions": [{
            "op": "WRITE_G", "value": g_ledger, "evidence_ids": ["evt_00003"], "confidence": .8,
        }]})}
        self._write_call(
            step0 / "00004-memory-g.json", role="memory", purpose="memory-g",
            step=0, request={"path": "/responses", "body": memory_body_g},
            parsed={"status": "ok", "value": memory_value_g},
            commit={
                "outcome": "write", "valid": True, "consumed": True,
                "coverage_advanced": True, "rendered_value": rendered_g,
                "ledger": g_ledger, "rendered_chars": len(rendered_g),
                "unresolved_chars": len("UNRESOLVED\n- Unverified — latest email from Nadia is deleted. search found a candidate but deletion is not verified. (evt_00003)"),
                "unresolved_count": 1, "done_count": 0, "ledger_chars": len(json.dumps(g_ledger, ensure_ascii=False, separators=(",", ":"))),
                "done_compacted": False,
            },
        )

        step1 = root / "tasks" / "task-000" / "attempt-1" / "step-01"
        self._write_call(
            step1 / "00001-actor.json", role="actor", purpose="actor",
            step=1, request={"path": "/responses", "body": request_body},
            parsed={"status": "invalid", "stage": "action_validation", "code": "invalid_action"},
            commit=None, state="error",
        )
        self._write_call(
            step1 / "00002-gate-h.json", role="jev", purpose="gate-h",
            step=1, request={"path": "/v1/systemone", "body": {"state": gate_state, "questions": {}}},
            parsed={"status": "pending"}, commit=None, state="sent",
        )
        step2 = root / "tasks" / "task-000" / "attempt-2" / "step-00"
        finish_input = {**actor_input, "memory": {"h": "one email found", "g": ""}}
        finish_body = {
            "model": "actor-test",
            "input": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": json.dumps(finish_input)},
            ],
        }
        self._write_call(
            step2 / "00001-actor.json", role="actor", purpose="actor",
            step=0, request={"path": "/responses", "body": finish_body},
            parsed={"status": "ok", "value": {"kind": "finish", "answer": "deleted"}},
            commit={"action": {"kind": "finish", "answer": "deleted"}, "step": 0},
        )
        (root / "tasks" / "task-000" / "attempt-2" / "trace.jsonl").write_text(
            json.dumps({
                "sequence": 1,
                "type": "compression_decision",
                "step": 0,
                "role": "compress_g",
                "store": "g",
                "policy": "jev",
                "compress": True,
                "reason": "gate_fallback_forced",
                "fallback_reason": "gate_error_streak",
                "forced_after_errors": ["ResponseFailure", "ResponseFailure"],
                "projection": {"mode": "gate", "before_omitted_count": 1},
                "body_chars_before": 1200,
                "body_chars_after": 800,
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (root / "evaluation" / "task-000.json").write_text(json.dumps({
            "case_id": "task-000", "status": "completed", "attempts": 2,
            "official_correct": True, "failure_class": "none", "stop_reason": "finish",
        }), encoding="utf-8")

    def test_isolated_layout_uses_three_top_level_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = {
                "case_id": "task-000", "task_id": "fixture:0:isolated",
                "instruction": "Email task", "public_context": {},
                "domains": ["email"], "scenario": "single_domain",
                "source_domain": "email", "intent_operations": ["query"],
            }
            (root / "public" / "task-000" / "attempt-1").mkdir(parents=True)
            (root / "restricted" / "task-000" / "attempt-1" / "step-00").mkdir(parents=True)
            (root / "private-evaluation" / "task-000").mkdir(parents=True)
            (root / "layout.json").write_text(
                json.dumps({"schema_version": 1, "layout": "isolated"}), encoding="utf-8",
            )
            (root / "config.json").write_text(json.dumps({
                "benchmark": "workbench", "actor": {"model": "actor-test"},
                "run": {"method": "hg", "max_steps": 20, "compression_policy": "jev"},
            }), encoding="utf-8")
            (root / "tasks.json").write_text(json.dumps([task]), encoding="utf-8")
            (root / "public" / "task-000" / "task.json").write_text(json.dumps(task), encoding="utf-8")
            (root / "public" / "task-000" / "attempt-1" / "trace.jsonl").write_text("", encoding="utf-8")
            actor_input = {
                "task": task,
                "observation": {"messages": [{"role": "environment", "content": "Task started"}], "action_space": []},
                "memory": {"h": "", "g": ""}, "recent": [],
            }
            self._write_call(
                root / "restricted" / "task-000" / "attempt-1" / "step-00" / "00001-actor.json",
                role="actor", purpose="actor", step=0,
                request={"path": "/responses", "body": {"input": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": json.dumps(actor_input)},
                ]}},
                parsed={"status": "ok", "value": {"kind": "finish", "answer": "done"}},
                commit={"action": {"kind": "finish", "answer": "done"}, "step": 0},
            )
            (root / "private-evaluation" / "task-000" / "result.json").write_text(json.dumps({
                "case_id": "task-000", "status": "completed", "official_correct": True,
                "official_harmful_side_effect": False, "failure_class": "none",
            }), encoding="utf-8")

            loader = RunLoader(root)
            index = loader.run_index()
            detail = loader.task_detail("task-000")

            self.assertEqual(index["layout"], "isolated")
            self.assertTrue(index["source"]["private_evaluation_present"])
            self.assertEqual(detail["attempts"], [1])
            self.assertEqual(detail["calls"][0]["purpose"], "actor")
            self.assertEqual(detail["private_evaluation"]["official_correct"], True)

    def test_unified_layout_loads_attempts_repairs_and_raw_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root)
            loader = RunLoader(root)
            index = loader.run_index()
            detail = loader.task_detail("task-000")
            repair = next(call for call in detail["calls"] if call["repair"])
            raw = loader.api_call("task-000", repair["call_key"])

        self.assertEqual(loader.layout, "unified")
        self.assertEqual(index["status_counts"], {"completed": 1})
        self.assertEqual(detail["attempt_count"], 2)
        self.assertEqual([(step["attempt"], step["step"]) for step in detail["steps"]],
                         [(1, 0), (1, 1), (2, 0)])
        self.assertEqual(detail["initial"]["task"]["instruction"], "Delete the latest email from Nadia")
        self.assertEqual(detail["steps"][0]["action"]["name"], "email.search_emails")
        self.assertEqual(detail["steps"][0]["result"]["messages"][0]["content"], "found one email")
        self.assertEqual([row["role"] for row in detail["steps"][0]["memory_inputs"]],
                         ["compress_h", "compress_g"])
        self.assertEqual(detail["steps"][0]["compression_decisions"][0]["probability"], .8)
        self.assertEqual(detail["steps"][0]["memory_candidates"][0]["commit"]["outcome"], "write")
        g_candidate = detail["steps"][0]["memory_candidates"][1]
        self.assertEqual(g_candidate["g_ledger"]["predicates"][0]["id"], "delete_nadia_email")
        rendered_g = "UNRESOLVED\n- Unverified — latest email from Nadia is deleted. search found a candidate but deletion is not verified. (evt_00003)\n\nDONE\n- None."
        self.assertEqual(g_candidate["rendered_g"], rendered_g)
        self.assertEqual(g_candidate["unresolved_count"], 1)
        self.assertEqual(g_candidate["done_count"], 0)
        self.assertEqual(detail["steps"][0]["memory_inputs"][1]["previous_g_ledger"], None)
        self.assertEqual(detail["steps"][1]["runtime_errors"][0]["diagnostic"]["code"], "invalid_action")
        self.assertEqual(detail["final"]["finish_action"]["answer"], "deleted")
        fallback = detail["steps"][2]["compression_decisions"][0]
        self.assertEqual(fallback["reason"], "gate_fallback_forced")
        self.assertEqual(fallback["fallback_reason"], "gate_error_streak")
        self.assertEqual(fallback["forced_after_errors"], ["ResponseFailure", "ResponseFailure"])
        self.assertEqual(fallback["body_chars_before"], 1200)
        self.assertTrue(detail["steps"][2]["has_jev_activity"])

        self.assertEqual(repair["attempt"], 1)
        self.assertEqual(repair["step"], 0)
        self.assertEqual(raw["tokens"], {"in": 11, "out": 3})
        self.assertTrue(raw["commit"]["repaired"])
        self.assertIn("memory system", json.dumps(raw["request"], ensure_ascii=False))
        self.assertIn("one email found", json.dumps(raw["response"], ensure_ascii=False))

        sent = next(call for call in detail["calls"] if call["state"] == "sent")
        self.assertEqual(sent["purpose"], "gate-h")



if __name__ == "__main__":
    unittest.main()
