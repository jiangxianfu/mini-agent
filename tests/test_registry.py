import tempfile
import unittest
from pathlib import Path

from src.agent import AgentSession
from src.provider import ToolCall
from src.registry import RegisteredTool, ToolRegistry
from src.tools import definition


class Provider:
    def __init__(self):
        self.requests = []

    def stream(self, messages, tools):
        self.requests.append((list(messages), list(tools)))
        if messages[-1]["role"] == "tool":
            yield "finished"
        else:
            yield ToolCall("call", "external_tool", '{"value":"ok"}')


class RegistryTests(unittest.TestCase):
    def test_duplicates_are_explicit_errors(self):
        registry = ToolRegistry()
        tool = RegisteredTool(definition("a", "a", {}, []), lambda _: "ok")
        registry.register(tool)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            registry.register(tool)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            registry.get("missing")

    def test_registered_tools_require_approval_and_return_result(self):
        for approved in (False, True):
            with self.subTest(approved=approved), tempfile.TemporaryDirectory() as directory:
                provider = Provider()
                calls = []
                session = AgentSession(provider, Path(directory), approve=lambda name, args: approved)
                tool = RegisteredTool(
                    definition("external_tool", "test", {"value": {"type": "string"}}, ["value"]),
                    lambda args: calls.append(args) or "result",
                    requires_approval=True,
                )
                session.registry.register(tool)
                events = list(session.prompt("go"))
                self.assertEqual(len(calls), int(approved))
                self.assertIn("external_tool", [t["function"]["name"] for t in provider.requests[0][1]])
                self.assertEqual(provider.requests[1][0][-1]["content"],
                                 "result" if approved else "Tool error: Action was not approved by the user.")
                self.assertIn("tool_end" if approved else "tool_error", [event.kind for event in events])


if __name__ == "__main__":
    unittest.main()
