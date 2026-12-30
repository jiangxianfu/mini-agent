import json
import socket
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import uvicorn

from src.provider import ReasoningSummary, ToolCall
from src.web import create_app


class TestProvider:
    def stream(self, messages, tools):
        if messages[-1]["role"] == "tool":
            yield "finished: " + messages[-1]["content"]
        elif messages[-1]["content"] == "write":
            yield ToolCall("1", "write", '{"path":"test.txt","content":"hello"}')
        elif messages[-1]["content"] == "summary":
            yield ReasoningSummary("公开摘要")
            yield "finished"
        elif messages[-1]["content"] == "markdown":
            yield "# 标题\n\n| 列"
            yield " | 值 |\n| --- | --- |\n| 名称 | **示例** |\n\n"
            yield "```sql\nSELECT 1;\n```\n\n"
            yield '<script>alert(1)</script> [unsafe](javascript:alert(1)) ![image](https://example.com/image.png)'
        else:
            yield "reply: " + messages[-1]["content"]


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.socket = socket.socket()
        cls.socket.bind(("127.0.0.1", 0))
        cls.socket.listen(128)
        cls.base = f"http://127.0.0.1:{cls.socket.getsockname()[1]}"
        app = create_app(TestProvider, Path(cls.temp.name))
        cls.server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [cls.socket]}, daemon=True)
        cls.thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(0.05)
        if not cls.server.started:
            raise RuntimeError("Test server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=10)
        cls.socket.close()
        cls.temp.cleanup()

    def setUp(self):
        self.client = httpx.Client(base_url=self.base, headers={"Origin": self.base}, trust_env=False, timeout=10)
        self.addCleanup(self.client.close)
        response = self.client.post("/api/sessions")
        self.assertEqual(response.status_code, 200)
        self.session = response.json()["session_id"]

    def test_chat_stream_and_session_isolation(self):
        def chat(session, message):
            result = self.client.post("/api/chat", json={"session_id": session, "message": message})
            self.assertEqual(result.status_code, 200)
            return [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
        events = chat(self.session, "hello")
        self.assertEqual([event["kind"] for event in events], ["model_start", "text", "markdown", "done"])
        self.assertEqual(events[1]["text"], "reply: hello")
        self.assertEqual(chat(self.session, "second")[1]["text"], "reply: second")
        self.assertEqual(self.client.post("/api/chat", json={"session_id": "missing", "message": "a"}).status_code, 404)
        self.assertEqual([event["kind"] for event in chat(self.session, "summary")],
                         ["model_start", "reasoning_summary", "text", "markdown", "done"])

    def test_streamed_markdown_and_untrusted_html(self):
        response = self.client.post("/api/chat", json={"session_id": self.session, "message": "markdown"})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        markdown = [event["html"] for event in events if event["kind"] == "markdown"][-1]
        self.assertIn("<h1>标题</h1>", markdown)
        self.assertIn("<table>", markdown)
        self.assertIn("<strong>示例</strong>", markdown)
        self.assertIn("<code class=\"language-sql\">SELECT 1;", markdown)
        self.assertIn("&lt;script&gt;", markdown)
        self.assertNotIn("<script>", markdown)
        self.assertNotIn('href="javascript:', markdown)
        self.assertNotIn("<img", markdown)
        self.assertEqual(events[-1]["kind"], "done")

    def test_approval_and_single_active_turn(self):
        path = Path(self.temp.name, "test.txt")
        for allowed in (False, True):
            session = self.client.post("/api/sessions").json()["session_id"]
            with self.client.stream("POST", "/api/chat", json={"session_id": session, "message": "write"}) as response:
                self.assertEqual(response.status_code, 200)
                lines = response.iter_lines()
                next(line for line in lines if line.startswith("data: "))
                next(line for line in lines if line.startswith("data: "))
                event = json.loads(next(line for line in lines if line.startswith("data: "))[6:])
                self.assertEqual(event["kind"], "approval")
                self.assertEqual(event["arguments"]["content"], "hello")
                pending = self.client.post("/api/chat", json={"session_id": session, "message": "again"})
                self.assertEqual(pending.status_code, 409)
                answer = {"session_id": session, "approval_id": event["approval_id"], "approved": allowed}
                self.assertEqual(self.client.post("/api/approvals", json=answer).status_code, 200)
                self.assertEqual(self.client.post("/api/approvals", json=answer).status_code, 409)
                remainder = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
                self.assertEqual(remainder[-1]["kind"], "done")
                self.assertEqual(path.exists(), allowed)
        self.assertEqual(path.read_text(encoding="utf-8"), "hello")

    def test_origin_and_host_protection(self):
        self.assertEqual(self.client.post("/api/sessions", headers={"Origin": "http://evil.example"}).status_code, 403)
        self.assertEqual(self.client.get("/", headers={"Host": "evil.example"}).status_code, 403)
        self.assertEqual(self.client.post("/api/sessions", headers={"Origin": ""}).status_code, 403)

    def test_bad_skill_configuration_is_reported(self):
        skill = Path(self.temp.name, "skills", "bad")
        skill.mkdir(parents=True)
        try:
            (skill / "SKILL.md").write_text("missing frontmatter", encoding="utf-8")
            response = self.client.post("/api/sessions")
            self.assertEqual(response.status_code, 400)
            self.assertIn("frontmatter", response.json()["error"])
        finally:
            (skill / "SKILL.md").unlink()
            skill.rmdir()
            skill.parent.rmdir()


if __name__ == "__main__":
    unittest.main()
