from dataclasses import dataclass
from typing import Callable

from .tools import TOOL_DEFINITIONS, Tools


@dataclass(frozen=True)
class RegisteredTool:
    definition: dict
    execute: Callable[[object], str]
    requires_approval: bool = False
    approval_label: str | None = None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        name = tool.definition["function"]["name"]
        if name in self._tools:
            raise ValueError(f"Duplicate tool name: {name}")
        self._tools[name] = tool

    def definitions(self) -> list[dict]:
        return [tool.definition for tool in self._tools.values()]

    def get(self, name: str) -> RegisteredTool:
        try:
            return self._tools[name]
        except KeyError:
            raise ValueError(f"Unknown tool: {name}") from None


def builtin_registry(tools: Tools) -> ToolRegistry:
    registry = ToolRegistry()
    for definition in TOOL_DEFINITIONS:
        name = definition["function"]["name"]
        registry.register(RegisteredTool(
            definition,
            lambda arguments, name=name: tools.execute(name, arguments),
            requires_approval=name in ("write", "edit", "bash"),
        ))
    return registry
