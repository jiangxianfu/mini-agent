import codecs
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def definition(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


TOOL_DEFINITIONS = [
    definition("read", "Read a UTF-8 text file in the workspace; offset is 1-based.",
               {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 1},
                "limit": {"type": "integer", "minimum": 1}}, ["path"]),
    definition("write", "Create or overwrite a UTF-8 file; creates parent directories.",
               {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    definition("edit", "Apply unique, non-overlapping exact replacements to the original file.",
               {"path": {"type": "string"}, "edits": {"type": "array", "minItems": 1, "items": {
                   "type": "object", "properties": {"oldText": {"type": "string"},
                                                    "newText": {"type": "string"}},
                   "required": ["oldText", "newText"], "additionalProperties": False,
               }}}, ["path", "edits"]),
    definition("bash", "Run a shell command in the workspace (PowerShell on Windows, bash elsewhere).",
               {"command": {"type": "string"},
                "timeout": {"type": "number", "exclusiveMinimum": 0, "maximum": 3600}}, ["command"]),
]

MAX_OUTPUT = 50 * 1024
MAX_LINES = 2000


class Tools:
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    def execute(self, name: str, arguments: object) -> str:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        schemas = {item["function"]["name"]: item["function"]["parameters"] for item in TOOL_DEFINITIONS}
        if name not in schemas:
            raise ValueError(f"Unknown tool: {name}")
        schema = schemas[name]
        if set(arguments) - set(schema["properties"]):
            raise ValueError("Unexpected tool arguments.")
        if set(schema["required"]) - set(arguments):
            raise ValueError("Missing required tool arguments.")
        if name == "bash":
            return self._bash(arguments)
        path = arguments["path"]
        if not isinstance(path, str) or not path:
            raise ValueError("path must be a non-empty string.")
        candidate = Path(path)
        if candidate.is_absolute():
            raise ValueError("path must be relative to the workspace.")
        target = (self.workspace / candidate).resolve()
        if not target.is_relative_to(self.workspace):
            raise ValueError("path must stay inside the workspace.")
        if name == "read":
            return self._read(target, arguments)
        if name == "write":
            content = arguments["content"]
            if not isinstance(content, str):
                raise ValueError("content must be a string.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
            return f"Successfully wrote to {path}"
        return self._edit(target, path, arguments["edits"])

    def _read(self, target: Path, arguments: dict) -> str:
        offset = arguments.get("offset", 1)
        limit = arguments.get("limit", MAX_LINES)
        if type(offset) is not int or offset < 1 or type(limit) is not int or limit < 1:
            raise ValueError("offset and limit must be positive integers.")
        data = bytearray()
        line_number = 1
        selected = 0
        truncated = False
        with target.open("rb") as file:
            while chunk := file.readline(MAX_OUTPUT + 1):
                if line_number < offset:
                    if chunk.endswith(b"\n"):
                        line_number += 1
                    continue
                if selected >= min(limit, MAX_LINES):
                    truncated = limit > MAX_LINES
                    break
                if len(data) + len(chunk) > MAX_OUTPUT:
                    data.extend(chunk[:MAX_OUTPUT - len(data)])
                    truncated = True
                    break
                data.extend(chunk)
                selected += 1
                line_number += 1
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        result = decoder.decode(data, final=not truncated)
        if truncated:
            result += "\n[Output truncated; narrow the line range or use a shell command for very long lines.]"
        return result

    def _edit(self, target: Path, path: str, edits: object) -> str:
        if not isinstance(edits, list) or not edits:
            raise ValueError("edits must be a non-empty array.")
        original = target.read_bytes().decode("utf-8")
        replacements: list[tuple[int, int, str]] = []
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {"oldText", "newText"}:
                raise ValueError("Each edit must contain only oldText and newText.")
            old, new = edit["oldText"], edit["newText"]
            if not isinstance(old, str) or not old or not isinstance(new, str):
                raise ValueError("oldText must be a non-empty string and newText must be a string.")
            first = original.find(old)
            if first < 0:
                raise ValueError("oldText was not found; no edits were applied.")
            if original.find(old, first + 1) >= 0:
                raise ValueError("oldText is not unique; no edits were applied.")
            replacements.append((first, first + len(old), new))
        replacements.sort(key=lambda item: item[0])
        if any(left[1] > right[0] for left, right in zip(replacements, replacements[1:])):
            raise ValueError("Edits overlap; no edits were applied.")
        result = original
        for start, end, new in reversed(replacements):
            result = result[:start] + new + result[end:]
        target.write_bytes(result.encode("utf-8"))
        return f"Successfully edited {path} ({len(edits)} replacement(s))"

    def _bash(self, arguments: dict) -> str:
        command = arguments["command"]
        timeout = arguments.get("timeout", 60)
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 3600:
            raise ValueError("timeout must be a number between 0 and 3600 seconds.")
        shell = (shutil.which("pwsh") or shutil.which("powershell")) if os.name == "nt" else shutil.which("bash")
        if not shell:
            raise ValueError("PowerShell (Windows) or bash is required to run commands.")
        script = command + "\nif (-not $?) { exit 1 }"
        args = [shell, "-NoProfile", "-NonInteractive", "-Command", script] if os.name == "nt" else [shell, "-c", command]
        with tempfile.TemporaryFile() as output:
            try:
                completed = subprocess.run(args, cwd=self.workspace, stdin=subprocess.DEVNULL,
                                           stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise ValueError(f"Command timed out after {timeout} seconds; child processes may still be running.") from error
            size = output.tell()
            output.seek(max(0, size - MAX_OUTPUT))
            text = output.read().decode("utf-8", errors="replace")
        lines = text.splitlines()
        truncated = size > MAX_OUTPUT or len(lines) > MAX_LINES
        result = "\n".join(lines[-MAX_LINES:])
        if truncated:
            result = "[Output truncated; showing the end.]\n" + result
        result = f"{result}\n[exit code: {completed.returncode}]"
        if completed.returncode:
            raise ValueError(f"Command failed: {result}")
        return result
