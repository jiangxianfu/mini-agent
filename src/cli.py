import argparse
import json
import os
import sys
from pathlib import Path

from openai import OpenAIError
from dotenv import load_dotenv

from .agent import AgentSession
from .mcp_client import MCPClientError
from .provider import ChatCompletionsProvider, DemoProvider, ResponsesProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniCLI: a small workspace coding agent")
    parser.add_argument("-p", "--prompt", help="Run one prompt and exit")
    parser.add_argument("--demo", action="store_true", help="Use the offline demo provider")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api", choices=("responses", "chat"),
                        default=os.environ.get("OPENAI_API", "responses"),
                        help="OpenAI API: responses (default) or chat")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--allow-actions", action="store_true",
                        help="Allow write, edit and shell commands without confirmation")
    return parser


def confirm_action(name: str, arguments: object) -> bool:
    if not sys.stdin.isatty():
        hint = "" if name == "mcp_connect" or name.startswith("MCP ") else " (or --allow-actions)"
        print(f"[tool] {name} denied: confirmation requires a terminal{hint}.", file=sys.stderr)
        return False
    print(f"\nAction requires approval: {name}\n{json.dumps(arguments, ensure_ascii=False, indent=2)}")
    try:
        return input("Allow? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        print("\nAction denied.", file=sys.stderr)
        return False


def run_prompt(session: AgentSession, text: str) -> bool:
    text_open = False
    try:
        for event in session.prompt(text):
            if event.kind == "text":
                print(event.text, end="", flush=True)
                text_open = True
            elif event.kind == "tool_start":
                if text_open:
                    print()
                    text_open = False
                print(f"[tool] {event.text}", flush=True)
            elif event.kind == "tool_error":
                print(f"[{event.text}]", file=sys.stderr, flush=True)
            elif event.kind == "extension_status":
                if text_open:
                    print()
                    text_open = False
                print(f"[extension] {event.text}", flush=True)
        if text_open:
            print()
        return True
    except (OpenAIError, RuntimeError, ValueError, OSError) as error:
        if text_open:
            print()
        print(f"Error: {error}", file=sys.stderr)
        return False
    except KeyboardInterrupt:
        if text_open:
            print()
        print("Interrupted; this turn was discarded.", file=sys.stderr)
        return False


def main() -> int:
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    parser = build_parser()
    args = parser.parse_args()
    if args.api not in ("responses", "chat"):
        parser.error(f"invalid choice for OPENAI_API: {args.api!r} (choose from 'responses', 'chat')")
    if not args.workspace.is_dir():
        print(f"Error: workspace is not a directory: {args.workspace}", file=sys.stderr)
        return 2
    if args.demo:
        provider = DemoProvider()
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("Error: set OPENAI_API_KEY, or use --demo for offline mode.", file=sys.stderr)
            return 2
        try:
            provider_class = ResponsesProvider if args.api == "responses" else ChatCompletionsProvider
            provider = provider_class(api_key, args.model, args.base_url)
        except (OpenAIError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
    if args.allow_actions:
        print("Warning: write, edit and shell actions are allowed without confirmation.", file=sys.stderr)
    try:
        session = AgentSession(provider, args.workspace,
                               approve=(lambda name, arguments: True if args.allow_actions and name != "mcp_connect"
                                        and not name.startswith("MCP ") else confirm_action(name, arguments)))
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    session.oauth_notify = lambda name, url: print(
        f"\nMCP {name} requires OAuth authorization. Open this URL in your browser:\n{url}", flush=True)
    try:
        return interact(session, args)
    finally:
        try:
            session.close()
        except MCPClientError as error:
            print(f"MCP cleanup failed: {error}", file=sys.stderr)


def interact(session: AgentSession, args: argparse.Namespace) -> int:
    if args.prompt is not None:
        return 0 if run_prompt(session, args.prompt) else 1
    mode = "demo" if args.demo else f"{args.model} / {args.api}"
    print(f"MiniCLI [{mode}]  |  /help for commands  |  workspace: {args.workspace.resolve()}")
    while True:
        try:
            text = input("\nYou > ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nBye.")
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/help":
            print("/help  show commands\n/clear  clear conversation\n/exit  quit")
            continue
        if text == "/clear":
            session.clear()
            print("Conversation cleared.")
            continue
        run_prompt(session, text)


if __name__ == "__main__":
    raise SystemExit(main())
