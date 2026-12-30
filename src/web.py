import argparse
import asyncio
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from markdown_it import MarkdownIt
from openai import OpenAIError
from pydantic import BaseModel, StrictBool

from .agent import AgentSession
from .mcp_client import MCPClientError
from .provider import ChatCompletionsProvider, DemoProvider, Provider, ResponsesProvider

STATIC = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)


@dataclass
class Approval:
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


@dataclass
class WebSession:
    agent: AgentSession
    lock: threading.Lock = field(default_factory=threading.Lock)
    approvals_lock: threading.Lock = field(default_factory=threading.Lock)
    approvals: dict[str, Approval] = field(default_factory=dict)


class ChatInput(BaseModel):
    session_id: str
    message: str


class ApprovalInput(BaseModel):
    session_id: str
    approval_id: str
    approved: StrictBool


def create_app(provider_factory: Callable[[], Provider], workspace: Path) -> FastAPI:
    sessions: dict[str, WebSession] = {}
    sessions_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        with sessions_lock:
            active_sessions = list(sessions.values())
        for session in active_sessions:
            with session.approvals_lock:
                for approval in session.approvals.values():
                    approval.event.set()
            def close_session():
                with session.lock:
                    session.agent.close()
            try:
                await asyncio.to_thread(close_session)
            except MCPClientError:
                logger.exception("MCP cleanup failed")

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        hostname = host.rsplit(":", 1)[0] if ":" in host else host
        if hostname not in ("127.0.0.1", "localhost"):
            return JSONResponse({"error": "Only local access is allowed."}, status_code=403)
        if request.method == "POST" and request.headers.get("origin") != f"http://{host}":
            return JSONResponse({"error": "Invalid request origin."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/style.css")
    def stylesheet():
        return FileResponse(STATIC / "style.css", media_type="text/css")

    @app.get("/app.js")
    def javascript():
        return FileResponse(STATIC / "app.js", media_type="application/javascript")

    @app.post("/api/sessions")
    def new_session():
        token = secrets.token_urlsafe(32)
        try:
            session = WebSession(AgentSession(provider_factory(), workspace))
        except (ValueError, OSError) as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        with sessions_lock:
            sessions[token] = session
        return {"session_id": token}

    def get_session(token: str) -> WebSession | None:
        with sessions_lock:
            return sessions.get(token)

    @app.post("/api/approvals")
    def approve(body: ApprovalInput):
        session = get_session(body.session_id)
        if session is None:
            return JSONResponse({"error": "Session not found."}, status_code=404)
        with session.approvals_lock:
            approval = session.approvals.get(body.approval_id)
            if approval is None or approval.event.is_set():
                return JSONResponse({"error": "Approval is no longer pending."}, status_code=409)
            approval.approved = body.approved
            approval.event.set()
        return {"ok": True}

    @app.post("/api/chat")
    async def chat(body: ChatInput):
        session = get_session(body.session_id)
        if session is None:
            return JSONResponse({"error": "Session not found."}, status_code=404)
        if not body.message.strip() or len(body.message) > 50000:
            return JSONResponse({"error": "Message must be 1–50000 characters."}, status_code=400)
        if not session.lock.acquire(blocking=False):
            return JSONResponse({"error": "This session is already running."}, status_code=409)

        loop = asyncio.get_running_loop()
        events: asyncio.Queue[dict | None] = asyncio.Queue()
        disconnected = threading.Event()

        def emit(event: dict | None) -> None:
            loop.call_soon_threadsafe(events.put_nowait, event)

        def confirm(name: str, arguments: object) -> bool:
            approval_id = secrets.token_urlsafe(24)
            approval = Approval()
            with session.approvals_lock:
                if disconnected.is_set():
                    return False
                session.approvals[approval_id] = approval
            emit({"kind": "approval", "approval_id": approval_id, "name": name, "arguments": arguments})
            signalled = approval.event.wait(120)
            with session.approvals_lock:
                session.approvals.pop(approval_id, None)
            return signalled and approval.approved and not disconnected.is_set()

        def work() -> None:
            markdown = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table").disable("image")
            text_parts: list[str] = []
            markdown_pending = False
            last_render = 0.0

            def flush_markdown() -> None:
                nonlocal markdown_pending, last_render
                if markdown_pending:
                    emit({"kind": "markdown", "html": markdown.render("".join(text_parts))})
                    markdown_pending = False
                    last_render = time.monotonic()

            try:
                session.agent.approve = confirm
                session.agent.oauth_notify = lambda name, url: emit(
                    {"kind": "oauth_authorization", "name": name, "url": url})
                for event in session.agent.prompt(body.message):
                    if disconnected.is_set():
                        break
                    if event.kind == "text":
                        text_parts.append(event.text)
                        markdown_pending = True
                        emit({"kind": event.kind, "text": event.text})
                        if time.monotonic() - last_render >= 0.08:
                            flush_markdown()
                    else:
                        if event.kind in ("model_start", "tool_start", "tool_end", "tool_error"):
                            flush_markdown()
                            text_parts.clear()
                        emit({"kind": event.kind, "text": event.text})
                if not disconnected.is_set():
                    flush_markdown()
                    emit({"kind": "done"})
            except (OpenAIError, RuntimeError, ValueError, OSError) as error:
                emit({"kind": "error", "text": str(error)})
            except Exception:
                logger.exception("Unexpected web agent error")
                emit({"kind": "error", "text": "Unexpected server error; see server logs."})
            finally:
                session.agent.approve = None
                session.agent.oauth_notify = None
                session.lock.release()
                emit(None)

        async def stream():
            worker = asyncio.create_task(asyncio.to_thread(work))
            try:
                while True:
                    event = await events.get()
                    if event is None:
                        break
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                disconnected.set()
                with session.approvals_lock:
                    for approval in session.approvals.values():
                        approval.event.set()
                # The worker may still be waiting for the model; it releases the lock on exit.
                if worker.done():
                    await worker

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    return app


def main() -> None:
    load_dotenv(Path.cwd() / ".env", override=False)
    parser = argparse.ArgumentParser(description="Mini Agent local web interface")
    parser.add_argument("--demo", action="store_true", help="Use the offline demo provider")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api", choices=("responses", "chat"),
                        default=os.environ.get("OPENAI_API", "responses"))
    args = parser.parse_args()
    if args.api not in ("responses", "chat"):
        parser.error("OPENAI_API must be responses or chat")
    if not args.workspace.is_dir():
        parser.error("workspace must be an existing directory")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.demo:
        factory = DemoProvider
    else:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            parser.error("set OPENAI_API_KEY or use --demo")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        base_url = os.environ.get("OPENAI_BASE_URL")
        provider_class = ResponsesProvider if args.api == "responses" else ChatCompletionsProvider
        factory = lambda: provider_class(key, model, base_url)
    print(f"Mini Agent Web: http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(create_app(factory, args.workspace), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
