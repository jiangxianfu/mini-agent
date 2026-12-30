import json
import socket
import ssl
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlencode
from unittest.mock import patch

import httpx

from src.mcp_client import MCPClient


def run_oauth_server(port):
    import uvicorn
    from fastapi import Request
    from fastapi.responses import JSONResponse, RedirectResponse
    from mcp.server.fastmcp import FastMCP
    from starlette.middleware.base import BaseHTTPMiddleware

    base = f"http://127.0.0.1:{port}"
    server = FastMCP("oauth-test", host="127.0.0.1", port=port)

    @server.tool()
    def echo(value: str) -> str:
        return "oauth:" + value

    app = server.streamable_http_app()

    async def resource(request):
        return JSONResponse({"resource": base + "/mcp", "authorization_servers": [base]})

    async def metadata(request):
        return JSONResponse({
            "issuer": base, "authorization_endpoint": base + "/authorize",
            "token_endpoint": base + "/token", "registration_endpoint": base + "/register",
            "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
        })

    async def register(request):
        data = await request.json()
        return JSONResponse({**data, "client_id": "test-client"}, status_code=201)

    async def authorize(request):
        params = request.query_params
        return RedirectResponse(params["redirect_uri"] + "?" + urlencode({
            "code": "test-code", "state": params["state"],
        }))

    async def token(request):
        data = parse_qs((await request.body()).decode())
        if data.get("code") != ["test-code"] or not data.get("code_verifier"):
            return JSONResponse({"error": "invalid_grant"}, status_code=400)
        return JSONResponse({"access_token": "local-test-token", "token_type": "Bearer", "expires_in": 3600})

    app.add_route("/.well-known/oauth-protected-resource/mcp", resource)
    app.add_route("/.well-known/oauth-authorization-server", metadata)
    app.add_route("/register", register, methods=["POST"])
    app.add_route("/authorize", authorize)
    app.add_route("/token", token, methods=["POST"])

    async def guard(request, call_next):
        if request.url.path == "/mcp" and request.headers.get("authorization") != "Bearer local-test-token":
            return JSONResponse({"error": "unauthorized"}, status_code=401,
                                headers={"WWW-Authenticate": f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource/mcp"'})
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=guard)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="critical")


class OAuthIntegrationTests(unittest.TestCase):
    def test_http_oauth_discovery_authorization_and_tool_call(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--server", str(port)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def stop():
            process.terminate()
            process.wait(timeout=10)
        self.addCleanup(stop)
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.2):
                    break
            except OSError:
                if process.poll() is not None:
                    self.fail("OAuth test server exited")
                time.sleep(.05)
        else:
            self.fail("OAuth test server did not start")
        with TemporaryDirectory() as workspace:
            Path(workspace, "mcp.json").write_text(json.dumps({
                "mcpServers": {"dot": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}
            }), encoding="utf-8")
            browser_errors = []
            browser_threads = []
            def open_browser(url):
                def visit():
                    try:
                        with httpx.Client(follow_redirects=True, trust_env=False, timeout=5) as browser:
                            response = browser.get(url)
                            response.raise_for_status()
                    except Exception as error:
                        browser_errors.append(error)
                thread = threading.Thread(target=visit)
                browser_threads.append(thread)
                thread.start()
            with patch("src.mcp_client.ssl.create_default_context", wraps=ssl.create_default_context) as context, \
                    MCPClient(workspace, timeout=5) as client:
                approvals = []
                client.connect("dot", lambda request: approvals.append(request) or True, open_browser)
                tool = client.list_tools()[0]["function"]["name"]
                result = client.call_tool(tool, {"value": "ok"})
                self.assertEqual(result["content"][0]["text"], "oauth:ok")
                self.assertEqual(approvals[0].address, f"http://127.0.0.1:{port}/mcp")
                context.assert_any_call()
            for thread in browser_threads:
                thread.join(10)
            self.assertTrue(browser_threads)
            self.assertEqual(browser_errors, [])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--server":
        run_oauth_server(int(sys.argv[2]))
    else:
        unittest.main()
