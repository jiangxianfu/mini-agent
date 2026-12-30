"""Synchronous, explicitly approved MCP connections for CLI and web callers.

Construct with a workspace and timeout, then call server_names(), connect(name, approve), list_tools(),
tool_info(mapped_name), call_tool(mapped_name, arguments), and close(). Config is
{"mcpServers": {"name": {"command": "...", "args": [], "env": {}}}} for
stdio, or {"type": "streamable-http", "url": "...", "headers": {}} for HTTP.
Strings may use ${ENV_NAME}; references in executables and HTTP destinations
(except the query) are rejected so approval sees the destination. ApprovalRequest
includes unexpanded arguments, but omits HTTP query and headers. The
callback must return exactly True and runs on every connection attempt. Callers
must authorize each tool call themselves. The client is a context manager.
"""

import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import re
import ssl
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.auth import OAuthClientProvider
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientMetadata


class MCPClientError(Exception):
    """A configuration, approval, connection, protocol, or cleanup failure."""


class MCPApprovalDenied(MCPClientError):
    pass


class MCPTimeout(MCPClientError):
    pass


@dataclass(frozen=True)
class ApprovalRequest:
    server: str
    transport: str
    command: str | None = None
    address: str | None = None
    arguments: tuple[str, ...] = ()


_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _expand(value):
    if isinstance(value, str):
        if "${" in _REF.sub("", value):
            raise MCPClientError("Invalid environment variable reference.")
        def substitute(match):
            name = match.group(1)
            if name not in os.environ:
                raise MCPClientError("A referenced environment variable is missing.")
            return os.environ[name]
        result = _REF.sub(substitute, value)
        if "\x00" in result:
            raise MCPClientError("Invalid environment variable value.")
        return result
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def _string(value):
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _load(workspace):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate key.")
            result[key] = value
        return result
    try:
        data = json.loads((Path(workspace) / "mcp.json").read_text(encoding="utf-8"),
                          object_pairs_hook=unique_object)
    except (OSError, UnicodeError, ValueError):
        raise MCPClientError("Unable to read valid workspace/mcp.json.") from None
    if not isinstance(data, dict) or set(data) != {"mcpServers"} or not isinstance(data["mcpServers"], dict):
        raise MCPClientError("mcp.json must contain only an mcpServers object.")
    servers = data["mcpServers"]
    for name, config in servers.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or not isinstance(config, dict):
            raise MCPClientError("Invalid MCP server configuration.")
        transport = config.get("type", "streamable-http" if "url" in config else "stdio")
        if transport == "stdio":
            if set(config) - {"type", "command", "args", "env"} or not _string(config.get("command")):
                raise MCPClientError("Invalid stdio server configuration.")
            if "${" in config["command"]:
                raise MCPClientError("Environment references are not allowed in the executable.")
            if not isinstance(config.get("args", []), list) or not all(isinstance(x, str) and "\x00" not in x for x in config.get("args", [])):
                raise MCPClientError("Invalid stdio arguments.")
            values = config.get("env", {})
        elif transport in ("streamable-http", "http"):
            if set(config) - {"type", "url", "headers"} or not _string(config.get("url")):
                raise MCPClientError("Invalid streamable HTTP server configuration.")
            if "${" in config["url"].split("?", 1)[0]:
                raise MCPClientError("Environment references are only allowed in URL query parameters.")
            _address(config["url"])
            values = config.get("headers", {})
        else:
            raise MCPClientError("Unsupported MCP transport.")
        if not isinstance(values, dict) or not all(_string(k) and isinstance(v, str) and "\x00" not in v for k, v in values.items()):
            raise MCPClientError("Invalid MCP environment or headers.")
        if transport == "stdio" and any("=" in key for key in values):
            raise MCPClientError("Invalid MCP environment name.")
        if transport in ("streamable-http", "http") and any(
            not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key) or "\r" in value or "\n" in value
            for key, value in values.items()
        ):
            raise MCPClientError("Invalid MCP HTTP headers.")
    return servers


def _address(url):
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.password is not None:
            raise ValueError()
        _ = parts.port
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    except ValueError:
        raise MCPClientError("Invalid MCP server URL.") from None


def _expand_url(url):
    parts = urlsplit(url)
    if parts.fragment:
        raise MCPClientError("MCP server URLs must not contain fragments.")
    if "${" in _REF.sub("", parts.query):
        raise MCPClientError("Invalid environment variable reference.")
    def substitute(match):
        name = match.group(1)
        if name not in os.environ:
            raise MCPClientError("A referenced environment variable is missing.")
        return quote(os.environ[name], safe="")
    return urlunsplit((parts.scheme, parts.netloc, parts.path,
                       _REF.sub(substitute, parts.query), ""))


class _TokenStorage:
    def __init__(self):
        self.tokens = None
        self.client_info = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client_info

    async def set_client_info(self, client_info):
        self.client_info = client_info


class _Connection:
    """One loop/thread per connection; SDK contexts enter and exit in the same task."""

    def __init__(self, config, workspace, timeout, oauth_notify=None):
        self.config, self.workspace, self.timeout = config, workspace, timeout
        self.oauth_notify = oauth_notify
        self.failure = False
        self.ready = concurrent.futures.Future()
        self.thread = threading.Thread(target=self._run, daemon=True, name="mcp-client")
        self.thread.start()

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.stop = asyncio.Event()
        task = asyncio.current_task()
        self.task = task
        oauth_enabled = ("url" in self.config and self.oauth_notify is not None
                         and not any(k.lower() == "authorization" for k in self.config.get("headers", {})))
        startup_timeout = max(self.timeout, 180) if oauth_enabled else self.timeout
        timer = self.loop.call_later(startup_timeout, task.cancel)
        try:
            async with AsyncExitStack() as stack:
                if "command" in self.config:
                    params = StdioServerParameters(command=self.config["command"],
                        args=self.config.get("args", []), env=self.config.get("env", {}),
                        cwd=self.workspace)
                    # Do not forward server stderr, which can contain secrets.
                    sink = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
                    streams = await stack.enter_async_context(stdio_client(params, errlog=sink))
                    await self._session(stack, streams[:2], timer)
                else:
                    auth = await self._oauth(stack) if oauth_enabled else None
                    http = await stack.enter_async_context(httpx.AsyncClient(
                        headers=self.config.get("headers", {}), timeout=self.timeout, trust_env=False,
                        verify=ssl.create_default_context(),
                        auth=auth))
                    streams = await stack.enter_async_context(
                        streamable_http_client(self.config["url"], http_client=http))
                    await self._session(stack, streams[:2], timer)
        except asyncio.CancelledError:
            if not self.ready.done():
                self.ready.set_exception(MCPTimeout("MCP connection timed out."))
        except BaseException:
            if not self.ready.done():
                self.ready.set_exception(MCPClientError(
                    "MCP connection or initialization failed; check the server, OAuth discovery and client registration."))
            else:
                self.failure = True
        finally:
            timer.cancel()
            if not self.ready.done():
                self.ready.set_exception(MCPClientError("MCP connection closed unexpectedly."))

    async def _oauth(self, stack):
        result = self.loop.create_future()

        async def receive(reader, writer):
            try:
                line = await asyncio.wait_for(reader.readline(), 5)
                parts = line.decode("ascii").strip().split(" ")
                target = urlsplit(parts[1]) if len(parts) == 3 and parts[0] == "GET" else None
                query = parse_qs(target.query) if target and target.path == "/callback" else {}
                if query.get("code") and query.get("state") and not result.done():
                    result.set_result((query["code"][0], query["state"][0]))
                    message = b"Authorization received. You can close this window."
                    status = b"200 OK"
                elif query.get("error") and not result.done():
                    result.set_exception(MCPClientError("OAuth authorization was denied."))
                    message, status = b"Authorization failed.", b"400 Bad Request"
                else:
                    message, status = b"Invalid callback.", b"400 Bad Request"
                writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: "
                             + str(len(message)).encode() + b"\r\n\r\n" + message)
                await writer.drain()
            except (OSError, UnicodeError, asyncio.TimeoutError):
                pass
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(receive, "127.0.0.1", 0, limit=16384)
        stack.push_async_callback(server.wait_closed)
        stack.callback(server.close)
        port = server.sockets[0].getsockname()[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"

        async def redirect(url):
            parts = urlsplit(url)
            if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")):
                raise MCPClientError("OAuth authorization URL must use HTTPS.")
            self.oauth_notify(url)

        async def callback():
            return await result

        return OAuthClientProvider(
            self.config["url"],
            OAuthClientMetadata(redirect_uris=[redirect_uri], client_name="Mini Agent",
                                token_endpoint_auth_method="none"),
            _TokenStorage(), redirect_handler=redirect, callback_handler=callback, timeout=180,
        )

    async def _session(self, stack, streams, timer):
        self.session = await stack.enter_async_context(ClientSession(*streams))
        await self.session.initialize()
        timer.cancel()
        self.ready.set_result(None)
        await self.stop.wait()

    def start(self):
        try:
            wait = max(self.timeout, 180) if "url" in self.config and self.oauth_notify is not None else self.timeout
            self.ready.result(wait + 10)
        except concurrent.futures.TimeoutError:
            self.close()
            raise MCPTimeout("MCP connection timed out during cleanup.") from None

    def request(self, operation):
        if not self.thread.is_alive():
            raise MCPClientError("MCP connection is closed.")
        async def run():
            return await asyncio.wait_for(operation(self.session), self.timeout)
        future = asyncio.run_coroutine_threadsafe(run(), self.loop)
        try:
            return future.result(self.timeout + 1)
        except (TimeoutError, concurrent.futures.TimeoutError):
            future.cancel()
            raise MCPTimeout("MCP request timed out.") from None
        except Exception:
            raise MCPClientError("MCP request failed.") from None

    def close(self):
        forced = False
        if self.thread.is_alive() and hasattr(self, "loop"):
            try:
                if not self.ready.done() and hasattr(self, "task"):
                    self.loop.call_soon_threadsafe(self.task.cancel)
                else:
                    self.loop.call_soon_threadsafe(self.stop.set)
            except RuntimeError:
                pass
            self.thread.join(5 if not self.ready.done() else self.timeout + 5)
        if self.thread.is_alive() and hasattr(self, "task"):
            forced = True
            try:
                self.loop.call_soon_threadsafe(self.task.cancel)
            except RuntimeError:
                pass
            self.thread.join(5)
        if self.thread.is_alive():
            raise MCPTimeout("MCP connection did not close in time.")
        if forced:
            raise MCPTimeout("MCP connection required forced cancellation.")
        if self.failure:
            raise MCPClientError("MCP connection or cleanup failed.")


class MCPClient:
    def __init__(self, workspace, timeout=30):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number.")
        self.workspace = Path(workspace).resolve()
        self._servers = _load(self.workspace)
        self.timeout = timeout
        self._connections = {}
        self._tools = {}
        self._lock = threading.RLock()
        self._closed = False

    def server_names(self):
        with self._lock:
            if self._closed:
                raise MCPClientError("MCP client is closed.")
            return list(self._servers)

    def connect(self, name, approve, oauth_notify=None):
        with self._lock:
            if self._closed:
                raise MCPClientError("MCP client is closed.")
            if not isinstance(name, str) or name not in self._servers:
                raise MCPClientError("Unknown MCP server.")
            if name in self._connections:
                raise MCPClientError("MCP server is already connected.")
            if not callable(approve):
                raise MCPClientError("An explicit startup approval callback is required.")
            raw = self._servers[name]
            config = _expand({key: value for key, value in raw.items() if key != "url"})
            if "url" in raw:
                config["url"] = _expand_url(raw["url"])
            if "command" in config:
                if not _string(config["command"]):
                    raise MCPClientError("Invalid stdio command.")
                request = ApprovalRequest(name, "stdio", command=raw["command"],
                                          arguments=tuple(raw.get("args", [])))
            else:
                _address(config["url"])
                # Show the unexpanded host/path, never query parameters or credentials.
                request = ApprovalRequest(name, "streamable-http", address=_address(raw["url"]))
            try:
                allowed = approve(request) is True
            except Exception:
                raise MCPClientError("MCP startup approval callback failed.") from None
            if not allowed:
                raise MCPApprovalDenied("MCP server startup was not approved.")
            if self._closed or name in self._connections:
                raise MCPClientError("MCP client state changed during approval.")
            connection = _Connection(config, self.workspace, self.timeout, oauth_notify)
            try:
                connection.start()
                tools = []
                cursor = None
                seen = set()
                while True:
                    page = connection.request(lambda session: session.list_tools(cursor=cursor))
                    tools.extend(page.tools)
                    cursor = page.nextCursor
                    if not cursor:
                        break
                    if cursor in seen:
                        raise MCPClientError("MCP tool pagination repeated a cursor.")
                    seen.add(cursor)
                    if len(seen) > 1000:
                        raise MCPClientError("MCP tool pagination exceeded the limit.")
                mapped = {}
                for tool in tools:
                    digest = hashlib.sha256(json.dumps([name, tool.name], ensure_ascii=True).encode()).hexdigest()[:24]
                    mapped_name = "mcp_" + digest
                    if mapped_name in mapped or mapped_name in self._tools:
                        raise MCPClientError("Duplicate or conflicting MCP tool name.")
                    mapped[mapped_name] = (name, tool.name, {
                        "type": "function", "function": {
                            "name": mapped_name, "description": tool.description or "",
                            "parameters": tool.inputSchema,
                        }})
                self._connections[name] = connection
                self._tools.update(mapped)
            except BaseException:
                connection.close()
                raise

    def list_tools(self, server=None):
        with self._lock:
            if self._closed:
                raise MCPClientError("MCP client is closed.")
            if server is not None and (not isinstance(server, str) or server not in self._connections):
                raise MCPClientError("MCP server is not connected.")
            # Return independent JSON-compatible copies.
            return json.loads(json.dumps([v[2] for v in self._tools.values() if server is None or v[0] == server]))

    def tool_info(self, name):
        """Return the server and original tool name for caller-side authorization."""
        with self._lock:
            if self._closed or not isinstance(name, str) or name not in self._tools:
                raise MCPClientError("Unknown or unavailable MCP tool.")
            server, original, _ = self._tools[name]
            return {"server": server, "name": original}

    def call_tool(self, name, arguments):
        with self._lock:
            if self._closed or not isinstance(name, str) or name not in self._tools:
                raise MCPClientError("Unknown or unavailable MCP tool.")
            if not isinstance(arguments, dict):
                raise MCPClientError("MCP tool arguments must be an object.")
            server, original, _ = self._tools[name]
            result = self._connections[server].request(lambda session: session.call_tool(original, arguments))
            if result.isError:
                raise MCPClientError("MCP tool reported an error.")
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)

    def close(self, server=None):
        with self._lock:
            if server is not None and (not isinstance(server, str) or server not in self._connections):
                raise MCPClientError("MCP server is not connected.")
            names = list(self._connections) if server is None else [server]
            errors = False
            for name in names:
                try:
                    self._connections[name].close()
                except MCPClientError:
                    errors = True
                    if self._connections[name].thread.is_alive():
                        continue
                del self._connections[name]
                self._tools = {key: value for key, value in self._tools.items() if value[0] != name}
            if server is None and not self._connections:
                self._closed = True
            if errors:
                raise MCPClientError("One or more MCP connections did not close.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
