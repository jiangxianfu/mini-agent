import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import uvicorn

from src.provider import ToolCall
from src.web import create_app


class OAuthToolProvider:
    def stream(self, messages, tools):
        if messages[-1]["role"] == "tool":
            yield "finished: " + messages[-1]["content"]
        else:
            tool = next(item for item in tools if "tool echo." in item["function"]["description"])
            yield ToolCall("1", tool["function"]["name"], '{"value":"web"}')


class MCPWebTests(unittest.TestCase):
    def test_oauth_and_separate_approvals_in_web_stream(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            oauth_port = sock.getsockname()[1]
        process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("test_mcp_oauth.py").resolve()),
                                    "--server", str(oauth_port)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def stop_process():
            process.terminate()
            process.wait(timeout=10)
        self.addCleanup(stop_process)
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", oauth_port), timeout=.2):
                    break
            except OSError:
                if process.poll() is not None:
                    self.fail("OAuth test server exited")
                time.sleep(.05)
        else:
            self.fail("OAuth test server did not start")

        with TemporaryDirectory() as workspace, socket.socket() as sock:
            Path(workspace, "mcp.json").write_text(json.dumps({"mcpServers": {"dot": {
                "type": "http", "url": f"http://127.0.0.1:{oauth_port}/mcp"
            }}}), encoding="utf-8")
            sock.bind(("127.0.0.1", 0))
            sock.listen(128)
            base = f"http://127.0.0.1:{sock.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(create_app(OAuthToolProvider, Path(workspace)), log_level="error"))
            before = set(threading.enumerate())
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(.05)
                self.assertTrue(server.started)
                with httpx.Client(base_url=base, headers={"Origin": base}, trust_env=False, timeout=15) as web:
                    session = web.post("/api/sessions").json()["session_id"]
                    approvals, kinds, texts = [], [], []
                    with web.stream("POST", "/api/chat", json={"session_id": session, "message": "go"}) as stream:
                        for line in stream.iter_lines():
                            if not line.startswith("data: "):
                                continue
                            event = json.loads(line[6:])
                            kinds.append(event["kind"])
                            if event["kind"] == "approval":
                                approvals.append(event["name"])
                                response = web.post("/api/approvals", json={
                                    "session_id": session, "approval_id": event["approval_id"], "approved": True,
                                })
                                self.assertEqual(response.status_code, 200)
                            elif event["kind"] == "oauth_authorization":
                                with httpx.Client(follow_redirects=True, trust_env=False, timeout=5) as browser:
                                    self.assertEqual(browser.get(event["url"]).status_code, 200)
                            elif "text" in event:
                                texts.append(event["text"])
                    self.assertEqual(approvals, ["mcp_connect", "MCP dot / echo"])
                    self.assertIn("oauth_authorization", kinds)
                    self.assertEqual(kinds[-1], "done")
                    self.assertTrue(any("oauth:web" in text for text in texts))
            finally:
                server.should_exit = True
                thread.join(timeout=15)
            self.assertFalse(thread.is_alive())
            self.assertFalse(any(t.name == "mcp-client" and t not in before for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
