import json
import os
import shutil
import socket
import subprocess
import sys
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.mcp_client import MCPApprovalDenied, MCPClient, MCPClientError, MCPTimeout


def run_server(transport, port=0):
    from mcp.server.fastmcp import FastMCP
    server = FastMCP("controlled-test", host="127.0.0.1", port=port)

    @server.tool()
    def echo(value: str) -> str:
        return "echo:" + value

    @server.tool()
    def fail() -> str:
        raise ValueError("controlled failure")

    @server.tool()
    async def slow() -> str:
        import asyncio
        await asyncio.sleep(5)
        return "late"

    if transport == "streamable-http":
        import uvicorn
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import Response
        app = server.streamable_http_app()

        async def record_shutdown(request, call_next):
            if request.query_params.get("token") != "secret&extra=1" or "extra" in request.query_params:
                return Response(status_code=400)
            response = await call_next(request)
            if request.method == "DELETE" and response.status_code < 400:
                Path(os.environ["MCP_HTTP_DELETE_MARKER"]).touch()
            return response

        app.add_middleware(BaseHTTPMiddleware, dispatch=record_shutdown)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="critical")
    else:
        server.run(transport=transport)


class MCPClientTests(unittest.TestCase):
    def setUp(self):
        self.workspace = ROOT / "tests" / (".mcp-test-" + uuid.uuid4().hex)
        self.workspace.mkdir()
        self.addCleanup(shutil.rmtree, self.workspace, ignore_errors=True)
        self.config = {"mcpServers": {"local": {
            "command": sys.executable, "args": [str(Path(__file__).resolve()), "--server", "stdio"],
            "env": {"TEST_SECRET": "${MCP_TEST_SECRET}"},
        }}}

    def write_config(self):
        (self.workspace / "mcp.json").write_text(json.dumps(self.config), encoding="utf-8")

    def test_stdio_handshake_calls_and_cleanup(self):
        self.write_config()
        with patch.dict(os.environ, {"MCP_TEST_SECRET": "hidden-secret"}):
            with MCPClient(self.workspace, timeout=3) as client:
                approvals = []
                client.connect("local", lambda request: approvals.append(request) or True)
                self.assertEqual(approvals[0].server, "local")
                self.assertEqual(approvals[0].command, sys.executable)
                self.assertNotIn("hidden-secret", repr(approvals))
                tools = client.list_tools()
                self.assertEqual(len(tools), 3)
                names = {client.tool_info(t["function"]["name"])["name"]: t["function"]["name"] for t in tools}
                self.assertEqual(client.tool_info(names["echo"])["server"], "local")
                result = client.call_tool(names["echo"], {"value": "hi"})
                self.assertEqual(result["content"][0]["text"], "echo:hi")
                with self.assertRaises(MCPClientError):
                    client.call_tool(names["fail"], {})
                with self.assertRaises(MCPTimeout):
                    client.call_tool(names["slow"], {})
                self.assertEqual(client.call_tool(names["echo"], {"value": "again"})["content"][0]["text"], "echo:again")
                connection = client._connections["local"]
                client.close("local")
                self.assertFalse(connection.thread.is_alive())
                with self.assertRaises(MCPClientError):
                    client.call_tool(names["echo"], {})
                self.assertEqual(client.list_tools(), [])

    def test_denial_and_explicit_failures(self):
        self.write_config()
        with patch.dict(os.environ, {"MCP_TEST_SECRET": "secret-value"}):
            client = MCPClient(self.workspace, timeout=1)
            with self.assertRaises(MCPApprovalDenied):
                client.connect("local", lambda request: False)
            self.assertEqual(client._connections, {})
            with self.assertRaises(MCPClientError):
                client.connect("local", None)
            with self.assertRaises(MCPClientError):
                client.connect("unknown", lambda request: True)
            client.close()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MCPClientError):
                MCPClient(self.workspace).connect("local", lambda request: True)
        self.config["mcpServers"]["local"] = {"command": "nonexistent-mcp-executable"}
        self.write_config()
        client = MCPClient(self.workspace, timeout=2)
        with self.assertRaises(MCPClientError):
            client.connect("local", lambda request: True)
        client.close()

    def test_bad_configuration(self):
        for data in ({}, {"mcpServers": []}, {"mcpServers": {"bad": {"url": "http://localhost", "command": "x"}}},
                     {"mcpServers": {"bad": {"command": "x", "args": "bad"}}},
                     {"mcpServers": {"bad": {"type": "sse", "url": "http://localhost"}}}):
            with self.subTest(data=data):
                self.config = data
                self.write_config()
                with self.assertRaises(MCPClientError):
                    MCPClient(self.workspace)
        (self.workspace / "mcp.json").write_text('{"mcpServers": {}, "mcpServers": {}}', encoding="utf-8")
        with self.assertRaises(MCPClientError):
            MCPClient(self.workspace)

    def test_streamable_http_handshake_and_close(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        marker = self.workspace / "http-session-deleted"
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--server", "streamable-http", str(port)],
                                   cwd=ROOT, env={**os.environ, "MCP_HTTP_DELETE_MARKER": str(marker)},
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.stop_server, process)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.2):
                    break
            except OSError:
                if process.poll() is not None:
                    self.fail("HTTP test server exited")
                time.sleep(.05)
        else:
            self.fail("HTTP test server did not start")
        self.config = {"mcpServers": {"http": {
            "url": f"http://127.0.0.1:{port}/mcp?token=${{MCP_TEST_SECRET}}",
            "headers": {"X-Test-Secret": "${MCP_TEST_SECRET}"},
        }}}
        self.write_config()
        with patch.dict(os.environ, {"MCP_TEST_SECRET": "secret&extra=1"}):
            with MCPClient(self.workspace, timeout=4) as client:
                self.assertEqual(client.server_names(), ["http"])
                requests = []
                client.connect("http", lambda request: requests.append(request) or True)
                self.assertEqual(requests[0].address, f"http://127.0.0.1:{port}/mcp")
                self.assertNotIn("secret&extra=1", repr(requests))
                name = next(t["function"]["name"] for t in client.list_tools()
                            if client.tool_info(t["function"]["name"])["name"] == "echo")
                self.assertEqual(client.call_tool(name, {"value": "http"})["content"][0]["text"], "echo:http")
                connection = client._connections["http"]
            self.assertFalse(connection.thread.is_alive())
            self.assertTrue(marker.exists())

    def test_denial_never_starts_and_handshake_timeout(self):
        marker = self.workspace / "started"
        script = f"from pathlib import Path; Path({str(marker)!r}).touch(); import time; time.sleep(20)"
        self.config = {"mcpServers": {"local": {"command": sys.executable, "args": ["-c", script]}}}
        self.write_config()
        client = MCPClient(self.workspace, timeout=.5)
        with self.assertRaises(MCPApprovalDenied):
            client.connect("local", lambda _: False)
        self.assertFalse(marker.exists())
        with self.assertRaises(MCPTimeout):
            client.connect("local", lambda _: True)
        self.assertTrue(marker.exists())
        self.assertEqual(client.list_tools(), [])
        client.close()

    def test_approval_is_repeated_and_mapping_is_stable(self):
        self.write_config()
        with patch.dict(os.environ, {"MCP_TEST_SECRET": "hidden-secret"}):
            with MCPClient(self.workspace, timeout=3) as client:
                approvals = []
                client.connect("local", lambda r: approvals.append(r) or True)
                initial = client.list_tools()
                client.close("local")
                client.connect("local", lambda r: approvals.append(r) or True)
                self.assertEqual(initial, client.list_tools())
                self.assertEqual(len(approvals), 2)

    def test_no_secrets_in_approval_or_errors(self):
        self.config = {"mcpServers": {"http": {
            "url": "http://127.0.0.1:1/mcp?token=${MCP_TEST_SECRET}",
            "headers": {"Authorization": "Bearer ${MCP_TEST_SECRET}"},
        }}}
        self.write_config()
        with patch.dict(os.environ, {"MCP_TEST_SECRET": "secret-value"}):
            client = MCPClient(self.workspace, timeout=1)
            approvals = []
            with self.assertRaises(MCPClientError) as error:
                client.connect("http", lambda r: approvals.append(r) or True)
            self.assertNotIn("secret-value", repr(approvals))
            self.assertNotIn("secret-value", str(error.exception))
            self.assertEqual(approvals[0].address, "http://127.0.0.1:1/mcp")
            client.close()

    @staticmethod
    def stop_server(process):
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--server":
        run_server(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        unittest.main()
