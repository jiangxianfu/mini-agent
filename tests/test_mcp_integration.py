import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.agent import AgentSession
from src.provider import ChatCompletionsProvider, ResponsesProvider, ToolCall
from test_cli import APIHandler


class MCPProvider:
    def __init__(self):
        self.requests = []

    def stream(self, messages, tools):
        self.requests.append((list(messages), list(tools)))
        if messages[-1]["role"] == "tool":
            yield "finished"
        else:
            tool = next(item for item in tools if "tool echo." in item["function"]["description"])
            yield ToolCall("1", tool["function"]["name"], '{"value":"hello"}')


class MCPIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name)
        (self.workspace / "mcp.json").write_text(json.dumps({"mcpServers": {"local": {
            "command": sys.executable,
            "args": [str(Path(__file__).with_name("test_mcp_client.py").resolve()), "--server", "stdio"],
        }}}), encoding="utf-8")

    def test_agent_registers_and_approves_each_call(self):
        provider = MCPProvider()
        approvals = []
        session = AgentSession(provider, self.workspace, approve=lambda name, args: approvals.append((name, args)) or True)
        self.addCleanup(session.close)
        events = list(session.prompt("go"))
        self.assertEqual([item[0] for item in approvals], ["mcp_connect", "MCP local / echo"])
        self.assertEqual(approvals[0][1]["args"][-1], "stdio")
        self.assertTrue(any("已连接" in event.text for event in events))
        self.assertIn("echo:hello", provider.requests[1][0][-1]["content"])
        connection = session._mcp._connections["local"]
        session.close()
        self.assertFalse(connection.thread.is_alive())

    def test_tool_denial_does_not_call_server(self):
        provider = MCPProvider()
        session = AgentSession(provider, self.workspace, approve=lambda name, args: name == "mcp_connect")
        self.addCleanup(session.close)
        events = list(session.prompt("go"))
        self.assertTrue(any(event.kind == "tool_error" and "not approved" in event.text for event in events))
        self.assertIn("not approved", provider.requests[1][0][-1]["content"])

    def test_denied_or_invalid_config_does_not_break_builtin_tools(self):
        class BuiltinProvider:
            def stream(self, messages, tools):
                self.tools = tools
                yield "ok"
        for invalid in (False, True):
            if invalid:
                (self.workspace / "mcp.json").write_text("{", encoding="utf-8")
            provider = BuiltinProvider()
            session = AgentSession(provider, self.workspace, approve=lambda name, args: False)
            events = list(session.prompt("go"))
            self.assertTrue(any(event.kind == "extension_status" and
                                ("未获批准" in event.text or "配置错误" in event.text) for event in events))
            self.assertIn("read", [item["function"]["name"] for item in provider.tools])
            self.assertEqual(events[-1].text, "ok")
            session.close()

    def test_dynamic_definitions_reach_both_model_apis(self):
        (self.workspace / "hello.txt").write_text("hello", encoding="utf-8")
        server = ThreadingHTTPServer(("127.0.0.1", 0), APIHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for provider_type in (ResponsesProvider, ChatCompletionsProvider):
                APIHandler.requests = []
                APIHandler.paths = []
                with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                    provider = provider_type("test-key", "test", f"http://127.0.0.1:{server.server_port}/v1")
                    session = AgentSession(provider, self.workspace, approve=lambda name, args: True)
                    try:
                        events = list(session.prompt("read hello"))
                        self.assertTrue(any(event.kind == "text" and "Found:" in event.text for event in events))
                        definitions = APIHandler.requests[0]["tools"]
                        functions = [item.get("function", item) for item in definitions]
                        self.assertTrue(any("MCP server local, tool echo." in item["description"] for item in functions))
                    finally:
                        session.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_cli_allow_actions_does_not_bypass_mcp_approval(self):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-m", "src.cli", "--workspace", str(self.workspace),
             "--demo", "--allow-actions", "-p", "hello"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", env=env, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("连接未获批准", result.stdout)
        self.assertTrue("confirmation requires a terminal" in result.stderr or "Action denied" in result.stderr)


if __name__ == "__main__":
    unittest.main()
