import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from src.cli import confirm_action


class APIHandler(BaseHTTPRequestHandler):
    requests = []
    authorization = None
    paths = []

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.requests.append(json.loads(self.rfile.read(length)))
        self.paths.append(self.path)
        self.__class__.authorization = self.headers.get("Authorization")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.path.endswith("/chat/completions"):
            self.chat_events()
            return
        if len(self.requests) == 1:
            write = self.requests[0]["input"][-1]["content"] == "write file"
            call = {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "write" if write else "read", "status": "completed",
                    "arguments": '{"path":"created.txt","content":"new"}' if write else '{"path":"hello.txt"}'}
            output = [{"type": "reasoning", "id": "rs_1", "summary": []}, call]
            events = []
        else:
            output = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "Found: hello", "annotations": []}]}]
            events = [{"type": "response.output_text.delta", "delta": part,
                       "item_id": "msg_1", "output_index": 0, "content_index": 0, "sequence_number": i}
                      for i, part in enumerate(("Found: ", "hello"))]
        events.append({"type": "response.completed", "sequence_number": 2, "response": {
            "id": "resp_1", "object": "response", "created_at": 0, "model": "test",
            "status": "completed", "output": output, "parallel_tool_calls": True,
            "tool_choice": "auto", "tools": []}})
        for event in events:
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def chat_events(self):
        if len(self.requests) == 1:
            choices = [
                {"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                           "function": {"name": "re", "arguments": '{"path":'}}]}},
                {"delta": {"tool_calls": [{"index": 0, "function": {
                    "name": "ad", "arguments": '"hello.txt"}'}}]}},
                {"delta": {}, "finish_reason": "tool_calls"},
            ]
        else:
            choices = [{"delta": {"content": "Found: "}}, {"delta": {"content": "hello"}},
                       {"delta": {}, "finish_reason": "stop"}]
        for choice in choices:
            choice["index"] = 0
            data = {"id": "test", "object": "chat.completion.chunk", "created": 0,
                    "model": "test", "choices": [choice]}
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format, *args):
        pass


class CLITests(unittest.TestCase):
    def setUp(self):
        APIHandler.requests = []
        APIHandler.paths = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), APIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_openai_compatible_stream_and_tool_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "hello.txt").write_text("hello", encoding="utf-8")
            Path(directory, ".env").write_text(
                "OPENAI_API_KEY=dotenv-key\nOPENAI_MODEL=dotenv-model\n", encoding="utf-8")
            env = os.environ.copy()
            env.pop("OPENAI_API_KEY", None)
            env.pop("OPENAI_API", None)
            env.update({"OPENAI_MODEL": "env-model", "NO_PROXY": "127.0.0.1", "PYTHONIOENCODING": "utf-8"})
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "--workspace", directory,
                 "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1", "-p", "read hello"],
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[tool] read", result.stdout)
        self.assertEqual([tool["name"] for tool in APIHandler.requests[0]["tools"]],
                         ["read", "write", "edit", "bash"])
        self.assertIn("Found: hello", result.stdout)
        self.assertEqual(len(APIHandler.requests), 2)
        self.assertTrue(all(path.endswith("/responses") for path in APIHandler.paths))
        self.assertEqual(APIHandler.authorization, "Bearer dotenv-key")
        self.assertEqual(APIHandler.requests[0]["model"], "env-model")
        self.assertTrue(all(set(request) == {"model", "input", "tools", "stream", "store"}
                            for request in APIHandler.requests))
        self.assertEqual(APIHandler.requests[1]["input"][-1]["output"], "hello")
        self.assertEqual(APIHandler.requests[1]["input"][-3]["type"], "reasoning")

    def test_chat_stream_tool_loop_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "hello.txt").write_text("hello", encoding="utf-8")
            Path(directory, ".env").write_text("OPENAI_API_KEY=test\nOPENAI_API=chat\n", encoding="utf-8")
            env = os.environ.copy()
            env.pop("OPENAI_API", None)
            env.pop("OPENAI_API_KEY", None)
            env.update({"NO_PROXY": "127.0.0.1", "PYTHONIOENCODING": "utf-8"})
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "--workspace", directory,
                 "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1"],
                input="read hello\nfollow up\n/exit\n",
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[tool] read", result.stdout)
        self.assertEqual(result.stdout.count("Found: hello"), 2)
        self.assertEqual(len(APIHandler.requests), 3)
        self.assertTrue(all(path.endswith("/chat/completions") for path in APIHandler.paths))
        first, second, third = APIHandler.requests
        self.assertEqual([tool["function"]["name"] for tool in first["tools"]],
                         ["read", "write", "edit", "bash"])
        self.assertEqual(second["messages"][-2]["tool_calls"][0]["function"],
                         {"name": "read", "arguments": '{"path":"hello.txt"}'})
        self.assertEqual(second["messages"][-1]["content"], "hello")
        self.assertEqual(third["messages"][-2]["content"], "Found: hello")
        self.assertEqual(third["messages"][-1]["content"], "follow up")
        self.assertTrue(all(set(request) == {"model", "messages", "tools", "stream"}
                            for request in APIHandler.requests))

    def test_invalid_api_rejected(self):
        env = os.environ.copy()
        env.update({"OPENAI_API": "invalid", "PYTHONIOENCODING": "utf-8"})
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "-p", "hello"],
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_api_option_overrides_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "hello.txt").write_text("hello", encoding="utf-8")
            env = os.environ.copy()
            env.update({"OPENAI_API_KEY": "test", "OPENAI_API": "chat",
                        "NO_PROXY": "127.0.0.1", "PYTHONIOENCODING": "utf-8"})
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "--api", "responses", "--workspace", directory,
                 "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1", "-p", "read hello"],
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(path.endswith("/responses") for path in APIHandler.paths))

    def test_missing_key_and_invalid_workspace_fail(self):
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        env["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "-p", "hello"],
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("OPENAI_API_KEY", result.stderr)
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "--demo", "--workspace", "missing-workspace-123"],
                capture_output=True, text=True, encoding="utf-8", env=env, cwd=directory, timeout=20,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("not a directory", result.stderr)

    def test_interactive_confirmation_requires_yes(self):
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="y"):
            self.assertTrue(confirm_action("write", {"path": "file", "content": "hello"}))
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value=""):
            self.assertFalse(confirm_action("bash", {"command": "echo hello"}))

    def test_noninteractive_actions_require_explicit_flag(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed), tempfile.TemporaryDirectory() as directory:
                APIHandler.requests = []
                env = os.environ.copy()
                env.update({"OPENAI_API_KEY": "test", "OPENAI_API": "responses",
                            "NO_PROXY": "127.0.0.1", "PYTHONIOENCODING": "utf-8"})
                args = [sys.executable, "-m", "src.cli", "--workspace", directory,
                        "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1", "-p", "write file"]
                if allowed:
                    args.append("--allow-actions")
                result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                        env=env, cwd=directory, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(Path(directory, "created.txt").exists(), allowed)
                content = APIHandler.requests[1]["input"][-1]["output"]
                self.assertIn("Successfully wrote" if allowed else "not approved", content)
                self.assertTrue(all(set(request) == {"model", "input", "tools", "stream", "store"}
                                    for request in APIHandler.requests))


if __name__ == "__main__":
    unittest.main()
