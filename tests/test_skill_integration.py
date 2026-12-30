import shutil
import unittest
import uuid
from pathlib import Path

from src.agent import AgentSession
from src.provider import ToolCall


class SkillProvider:
    def __init__(self):
        self.requests = []

    def stream(self, messages, tools):
        self.requests.append((list(messages), list(tools)))
        if messages[-1]["role"] == "tool":
            yield "finished"
        else:
            yield ToolCall("1", "load_skill", '{"name":"example"}')


class SkillIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(__file__).resolve().parent / (".skill-integration-" + uuid.uuid4().hex)
        self.workspace.mkdir()
        self.addCleanup(shutil.rmtree, self.workspace)

    def test_discovery_and_load_in_agent_loop(self):
        path = self.workspace / "skills" / "example"
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(
            "---\nname: example\ndescription: Help with examples\n---\nInstruction body\n",
            encoding="utf-8",
        )
        provider = SkillProvider()
        session = AgentSession(provider, self.workspace)
        events = list(session.prompt("use example"))
        self.assertIn("Help with examples", provider.requests[0][0][0]["content"])
        self.assertNotIn("Instruction body", provider.requests[0][0][0]["content"])
        definition = next(t["function"] for t in provider.requests[0][1] if t["function"]["name"] == "load_skill")
        self.assertIn('"name": "example"', definition["description"])
        self.assertIn('"description": "Help with examples"', definition["description"])
        self.assertNotIn("Instruction body", definition["description"])
        self.assertIn("Instruction body", provider.requests[1][0][-1]["content"])
        self.assertIn("load_skill", [event.text for event in events if event.kind == "tool_start"])

    def test_missing_skill_error_is_reported_to_caller_and_model(self):
        path = self.workspace / "skills" / "example"
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(
            "---\nname: example\ndescription: Example\n---\nBody\n", encoding="utf-8")
        provider = SkillProvider()
        session = AgentSession(provider, self.workspace)
        shutil.rmtree(path)
        events = list(session.prompt("use example"))
        self.assertTrue(any(event.kind == "tool_error" and "Unknown skill: example" in event.text for event in events))
        self.assertIn("Unknown skill: example", provider.requests[1][0][-1]["content"])


if __name__ == "__main__":
    unittest.main()
