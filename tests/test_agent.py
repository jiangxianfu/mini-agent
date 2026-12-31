import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.agent import AgentSession
from src.provider import ChatCompletionsProvider, DemoProvider, ReasoningSummary, ResponsesProvider, ToolCall
from src.tools import Tools


class ScriptedProvider:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.inputs = []

    def stream(self, messages, tools):
        self.inputs.append(list(messages))
        yield from next(self.replies)


class AgentTests(unittest.TestCase):
    def test_tool_loop_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "hello.txt").write_text("hello", encoding="utf-8")
            provider = ScriptedProvider([
                ["Reading.", ToolCall("1", "read", '{"path":"hello.txt"}')],
                ["Found: ", "hello"],
                ["Second answer"],
            ])
            session = AgentSession(provider, Path(directory))
            events = list(session.prompt("read it"))
            self.assertEqual([event.kind for event in events], ["model_start", "text", "tool_start", "tool_end",
                                                                "model_start", "text", "text"])
            self.assertEqual(events[3].text, "hello")
            self.assertEqual(provider.inputs[1][-1]["content"], "hello")
            list(session.prompt("again"))
            self.assertEqual(provider.inputs[2][-2]["content"], "Found: hello")
            session.clear()
            self.assertEqual(len(session.messages), 1)

    def test_tool_errors_are_returned_to_model(self):
        provider = ScriptedProvider([
            [ToolCall("1", "read", "{bad json")],
            ["Cannot read."],
        ])
        session = AgentSession(provider, Path.cwd())
        events = list(session.prompt("read"))
        self.assertEqual(events[2].kind, "tool_error")
        self.assertIn("Tool error:", events[2].text)
        self.assertEqual(provider.inputs[1][-1]["content"], events[2].text)

    def test_failed_turn_and_limit_do_not_change_history(self):
        provider = ScriptedProvider([
            [ToolCall("1", "read", '{"path":"README.md"}')],
            [ToolCall("2", "read", '{"path":"README.md"}')],
        ])
        session = AgentSession(provider, Path.cwd(), max_tool_rounds=1)
        with self.assertRaisesRegex(RuntimeError, "limit"):
            list(session.prompt("loop"))
        self.assertEqual(len(session.messages), 1)

    def test_demo_calls_tool(self):
        session = AgentSession(DemoProvider(), Path.cwd())
        events = list(session.prompt("读取文件"))
        self.assertIn("tool_start", [event.kind for event in events])
        self.assertIn("工具返回", "".join(event.text for event in events if event.kind == "text"))

    def test_write_requires_approval_and_reports_denial(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = ScriptedProvider([
                [ToolCall("1", "write", '{"path":"file","content":"new"}')],
                ["Done"],
            ])
            session = AgentSession(provider, Path(directory))
            events = list(session.prompt("write"))
            self.assertEqual(events[2].kind, "tool_error")
            self.assertIn("not approved", events[2].text)
            self.assertFalse(Path(directory, "file").exists())
            self.assertEqual(provider.inputs[1][-1]["content"], events[2].text)

    def test_approved_edit_is_visible_in_next_model_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "file")
            path.write_text("before", encoding="utf-8")
            provider = ScriptedProvider([
                [ToolCall("1", "edit", '{"path":"file","edits":[{"oldText":"before","newText":"after"}]}')],
                ["Done"],
            ])
            approved = []
            session = AgentSession(provider, Path(directory), approve=lambda name, args: approved.append((name, args)) or True)
            list(session.prompt("edit"))
            self.assertEqual(path.read_text(encoding="utf-8"), "after")
            self.assertEqual(approved[0][0], "edit")
            self.assertIn("Successfully edited", provider.inputs[1][-1]["content"])

    def test_incomplete_stream_is_an_error_and_rolls_back(self):
        class FakeStream:
            closed = False

            def __iter__(self):
                yield SimpleNamespace(type="response.output_text.delta", delta="partial")
                yield SimpleNamespace(type="response.incomplete")

            def close(self):
                self.closed = True

        stream = FakeStream()
        provider = ResponsesProvider("test", "test")
        provider.client = SimpleNamespace(responses=SimpleNamespace(
            create=lambda **kwargs: stream,
        ))
        session = AgentSession(provider, Path.cwd())
        with self.assertRaisesRegex(RuntimeError, "failed"):
            list(session.prompt("hello"))
        self.assertTrue(stream.closed)
        self.assertEqual(len(session.messages), 1)

    def test_summary_is_visible_but_not_part_of_assistant_text(self):
        provider = ScriptedProvider([[ReasoningSummary("摘要"), "回答"]])
        session = AgentSession(provider, Path.cwd())
        events = list(session.prompt("hello"))
        self.assertEqual([(event.kind, event.text) for event in events],
                         [("model_start", "正在请求模型"), ("reasoning_summary", "摘要"), ("text", "回答")])
        self.assertEqual(session.messages[-1]["content"], "回答")

    def test_long_history_is_summarized_and_recent_turns_are_kept(self):
        provider = ScriptedProvider([
            ["Old work summary."],
            ["Current answer."],
        ])
        session = AgentSession(provider, Path.cwd())
        session.messages.extend([
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old details " * 20},
            {"role": "user", "content": "recent request"},
            {"role": "assistant", "content": "recent answer"},
        ])
        session._CONTEXT_LIMIT_CHARS = 100
        session._CONTEXT_RETAIN_CHARS = 200

        list(session.prompt("current request"))

        summary_input, model_input = provider.inputs
        self.assertEqual(summary_input[0]["role"], "system")
        self.assertIn("old request", summary_input[1]["content"])
        self.assertEqual(model_input[1]["content"], "Summary of earlier conversation:\nOld work summary.")
        self.assertEqual(model_input[2]["content"], "recent request")
        self.assertEqual(model_input[-1]["content"], "current request")

    def test_failed_history_summary_does_not_change_session(self):
        class FailingProvider:
            def stream(self, messages, tools):
                raise RuntimeError("summary failed")
                yield  # Make this a generator.

        session = AgentSession(FailingProvider(), Path.cwd())
        session.messages.extend([
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer " * 20},
        ])
        session._CONTEXT_LIMIT_CHARS = 10
        original = list(session.messages)

        with self.assertRaisesRegex(RuntimeError, "summary failed"):
            list(session.prompt("current request"))

        self.assertEqual(session.messages, original)

    def test_responses_summary_delta_and_final_fallback(self):
        class FakeStream:
            def __init__(self, with_delta):
                self.with_delta = with_delta
                self.closed = False

            def __iter__(self):
                if self.with_delta:
                    yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="摘要")
                part = SimpleNamespace(type="summary_text", text="摘要")
                item = SimpleNamespace(type="reasoning", summary=[part],
                                       model_dump=lambda **kwargs: {"type": "reasoning", "summary": []})
                yield SimpleNamespace(type="response.completed",
                                      response=SimpleNamespace(status="completed", output=[item]))

            def close(self):
                self.closed = True

        for with_delta in (False, True):
            with self.subTest(with_delta=with_delta):
                stream = FakeStream(with_delta)
                provider = ResponsesProvider("test", "test")
                provider.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: stream))
                items = list(provider.stream([], []))
                self.assertEqual([item.text for item in items if isinstance(item, ReasoningSummary)], ["摘要"])
                self.assertTrue(stream.closed)

    def test_chat_incomplete_stream_rolls_back(self):
        class FakeStream:
            closed = False

            def __iter__(self):
                delta = SimpleNamespace(content="partial", refusal=None, tool_calls=None)
                yield SimpleNamespace(choices=[SimpleNamespace(index=0, finish_reason="length", delta=delta)])

            def close(self):
                self.closed = True

        stream = FakeStream()
        provider = ChatCompletionsProvider("test", "test")
        provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: stream,
        )))
        session = AgentSession(provider, Path.cwd())
        with self.assertRaisesRegex(RuntimeError, "length"):
            list(session.prompt("hello"))
        self.assertTrue(stream.closed)
        self.assertEqual(len(session.messages), 1)


class ToolTests(unittest.TestCase):
    def test_workspace_bounds_and_input_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = Tools(Path(directory))
            with self.assertRaisesRegex(ValueError, "inside"):
                tools.execute("read", {"path": "../outside"})
            with self.assertRaisesRegex(ValueError, "relative"):
                tools.execute("read", {"path": str(Path(directory).resolve())})
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                tools.execute("read", {"path": "file", "extra": True})
            with self.assertRaisesRegex(ValueError, "Unknown"):
                tools.execute("shell", {})

    def test_read_truncation_and_utf8_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = Tools(Path(directory))
            Path(directory, "large").write_bytes(b"x" * 65537)
            Path(directory, "binary").write_bytes(b"\xff")
            self.assertIn("Output truncated", tools.execute("read", {"path": "large"}))
            with self.assertRaises(UnicodeError):
                tools.execute("read", {"path": "binary"})


if __name__ == "__main__":
    unittest.main()
