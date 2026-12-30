from dataclasses import dataclass
from typing import Iterator, Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ResponseItems:
    items: list[dict]


@dataclass(frozen=True)
class ReasoningSummary:
    text: str


class Provider(Protocol):
    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str | ToolCall | ResponseItems | ReasoningSummary]: ...


class ResponsesProvider:
    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=0)
        self.model = model

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str | ToolCall | ResponseItems | ReasoningSummary]:
        inputs = []
        for message in messages:
            if message.get("role") == "provider_output":
                inputs.extend(message["items"])
            elif message.get("role") == "tool":
                inputs.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                               "output": message["content"]})
            else:
                inputs.append(message)
        definitions = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
        stream = self.client.responses.create(model=self.model, input=inputs, tools=definitions,
                                              stream=True, store=False)
        completed = None
        summary_streamed = False
        try:
            for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
                elif event.type == "response.refusal.delta":
                    yield event.delta
                elif event.type == "response.reasoning_summary_text.delta":
                    summary_streamed = True
                    yield ReasoningSummary(event.delta)
                elif event.type == "response.completed":
                    completed = event.response
                elif event.type in ("response.failed", "response.incomplete", "error"):
                    raise RuntimeError(f"Model response failed: {event}")
        finally:
            stream.close()
        if completed is None or completed.status != "completed":
            raise RuntimeError("Model response did not complete normally.")
        if not summary_streamed:
            for item in completed.output:
                if item.type == "reasoning":
                    for part in item.summary:
                        if part.type == "summary_text" and part.text:
                            yield ReasoningSummary(part.text)
        items = [item.model_dump(exclude_none=True) for item in completed.output]
        yield ResponseItems(items)
        for item in completed.output:
            if item.type == "function_call":
                if not item.call_id or not item.name or item.arguments is None:
                    raise ValueError("The model returned an incomplete tool call.")
                yield ToolCall(item.call_id, item.name, item.arguments)


class ChatCompletionsProvider:
    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=0)
        self.model = model

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str | ToolCall]:
        pending: dict[int, dict[str, str]] = {}
        finish_reason = None
        stream = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, stream=True,
        )
        try:
            for chunk in stream:
                for choice in chunk.choices:
                    if choice.index != 0:
                        raise ValueError("The model returned an unexpected choice.")
                    if choice.finish_reason is not None:
                        finish_reason = choice.finish_reason
                    if choice.delta.content:
                        yield choice.delta.content
                    if choice.delta.refusal:
                        yield choice.delta.refusal
                    for call in choice.delta.tool_calls or []:
                        item = pending.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                        if call.id:
                            item["id"] += call.id
                        if call.function:
                            item["name"] += call.function.name or ""
                            item["arguments"] += call.function.arguments or ""
        finally:
            stream.close()
        if finish_reason not in ("stop", "tool_calls"):
            raise RuntimeError(f"Model response did not complete normally: {finish_reason}")
        if (finish_reason == "tool_calls") != bool(pending):
            raise ValueError("The model returned inconsistent tool calls.")
        for index in sorted(pending):
            item = pending[index]
            if not item["id"] or not item["name"]:
                raise ValueError("The model returned an incomplete tool call.")
            yield ToolCall(**item)


class DemoProvider:
    """Deterministic offline provider for trying the CLI without credentials."""

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str | ToolCall]:
        last = messages[-1]
        if last["role"] == "tool":
            yield "工具返回：\n"
            yield last["content"]
            return
        text = last["content"]
        if any(word in text.lower() for word in ("文件", "read", "读取")):
            yield "我先读取工作区中的 README.md。\n"
            yield ToolCall("demo-call", "read", '{"path":"README.md","limit":10}')
        else:
            yield "这是离线演示模式，不会调用真实模型。"
            yield "试试输入“读取文件”，体验工具调用。"
