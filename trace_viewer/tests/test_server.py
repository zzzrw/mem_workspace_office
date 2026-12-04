from __future__ import annotations

import http.client
import json
import threading
import unittest
from pathlib import Path
from urllib.parse import quote

from trace_viewer.server import create_server


REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH = REPO_ROOT / "runs/memory-batch1-20261119"


class ViewerServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(BATCH, host="127.0.0.1", port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, path: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(method, path)
            response = conn.getresponse()
            body = response.read()
            headers = {key.lower(): value for key, value in response.getheaders()}
            return response.status, headers, body
        finally:
            conn.close()

    def json_request(self, path: str) -> tuple[int, dict[str, str], object]:
        status, headers, body = self.request(path)
        return status, headers, json.loads(body)

    def test_run_index_and_security_headers(self) -> None:
        status, headers, payload = self.json_request("/api/run")
        self.assertEqual(status, 200)
        self.assertEqual(payload["task_count"], 30)
        self.assertEqual(headers["cache-control"], "no-store, max-age=0")
        self.assertIn("default-src 'self'", headers["content-security-policy"])
        self.assertNotIn("/home/zat", json.dumps(payload, ensure_ascii=False))

    def test_task_data_and_raw_api_routes(self) -> None:
        status, _, detail = self.json_request("/api/task/task-002")
        self.assertEqual(status, 200)
        self.assertEqual(detail["status_detail"], "invalid_dsml_action")

        table = quote(detail["initial_tables"][0]["table_key"], safe="")
        status, _, page = self.json_request(f"/api/task/task-002/data/{table}?limit=5&q=Cameron")
        self.assertEqual(status, 200)
        self.assertLessEqual(len(page["rows"]), 5)
        self.assertGreater(page["total"], 0)

        call_key = quote(detail["calls"][0]["call_key"], safe="")
        status, _, call = self.json_request(f"/api/task/task-002/api/{call_key}")
        self.assertEqual(status, 200)
        self.assertIn("request", call)
        self.assertIn("response", call)
        self.assertNotIn("/home/zat", json.dumps(call, ensure_ascii=False))

    def test_static_assets_load(self) -> None:
        for path, content_type in [
            ("/", "text/html"),
            ("/app.js", "text/javascript"),
            ("/style.css", "text/css"),
        ]:
            status, headers, body = self.request(path)
            self.assertEqual(status, 200, path)
            self.assertIn(content_type, headers["content-type"])
            self.assertTrue(body, path)

    def test_step_render_order_places_gate_before_memory_update(self) -> None:
        status, _, body = self.request("/app.js")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("function renderAnswerValue(value)", text)
        render_step = text[text.index("function renderStep"):]
        h_gate = render_step.index('renderJevLane(step, task, "gate", "compress_h")')
        h_update = render_step.index('renderMemoryLane(step, task, "update", "compress_h")')
        g_gate = render_step.index('renderJevLane(step, task, "gate", "compress_g")')
        g_update = render_step.index('renderMemoryLane(step, task, "update", "compress_g")')
        boundary = render_step.index('renderBoundaryLane(step)')
        score = render_step.index('renderJevLane(step, task, "score", "compress_g")')
        self.assertLess(h_gate, h_update)
        self.assertLess(h_update, g_gate)
        self.assertLess(g_gate, g_update)
        self.assertLess(g_update, boundary)
        self.assertLess(boundary, score)
        self.assertIn("两条可重叠的事件流", text)
        self.assertIn("not_called 不是 KEEP", text)
        self.assertIn("recent 覆盖审计", text)
        self.assertIn("H cursor=", text)
        self.assertIn("empty-store guard", text)
        self.assertIn("coverage 未推进；另一侧不受影响", text)

    def test_unknown_and_traversal_routes_are_rejected(self) -> None:
        for path in [
            "/api/task/missing",
            "/api/task/task-002/data/not-a-table.csv",
            "/api/task/task-002/api/missing.json",
            "/api/task/%2e%2e",
            "/api/task/task-002/data/%2e%2e",
        ]:
            status, _, _ = self.request(path)
            self.assertEqual(status, 404, path)

    def test_viewer_is_read_only(self) -> None:
        status, _, payload = self.json_request("/api/run")
        self.assertEqual(status, 200)
        status, _, body = self.request("/api/run", method="POST")
        self.assertEqual(status, 405)
        self.assertIn("read-only", json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
